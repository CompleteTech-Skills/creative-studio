"""Procedural texture sets: exact repeat, fixed pixels, real records and safe failures."""
import contextlib
from decimal import Context, Decimal, Inexact, localcontext
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
from PIL import Image

import atomic_publish
from lookdev_contracts import Registry, canonical_bytes, default_surface, validate_resource
import lookdev_procedural_textures as proc
from lookdev_textures import linear_to_srgb, verify_texture_document
from rig_errors import RigError

TIME = '2026-01-31T12:00:00Z'
# Small recipes that still use every branch of a pattern.
SMALL = {
    'brushed_metal': dict(strands=12, streaks=3, octaves=3),
    'grid_tile': dict(columns=3, rows=2, gap=.05, bevel=.04),
    'wood_grain': dict(rings=5, fibers=12),
    'woven_fabric': dict(warp_threads=8, weft_threads=4, over=3, under=1),
    'micro_noise': dict(cells=4, octaves=4),
}
# SHA-256 of the pixels of all six maps at 96x64 and seed 5. A change here means that
# existing recipes give other textures, so VERSION must go up as well.
PIXELS = {
    'brushed_metal': '5255d376d6d32dd49d958f151161538b73a555747abfd489bd20d548d0d1a164',
    'grid_tile': '532f1f69138761abab24415e913eba8b1c471ccde353427b963c8eb3adbf1d65',
    'wood_grain': '8b78d3c43016469b7ed17cb69302eb5e1ddc83da69d9b607191f8179059985fe',
    'woven_fabric': '491584e27e01c21edc4095f76a3203035b48ca13776dd2fac7db43a1242eab88',
    'micro_noise': '945653dc4fff193dc1113bcdc6bcef28d2d5e8620a4820ba7e05310c740e9117',
}


def small(pattern, *, width=96, height=64, seed=5, parameters=None, **options):
    return proc.synthesize(pattern, width=width, height=height, seed=seed,
                           parameters={**SMALL[pattern], **(parameters or {})}, **options)


def decode(item):
    with Image.open(io.BytesIO(item.png)) as image:
        return np.array(image)


def steps(pixels, axis):
    """Largest change between neighbors inside the texture, and across its seam."""
    values = np.moveaxis(pixels.astype(int), axis, 0)
    return np.abs(np.diff(values, axis=0)).max(), np.abs(values[0] - values[-1]).max()


class PixelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = {pattern: small(pattern) for pattern in proc.PATTERNS}

    def test_every_pattern_gives_every_map(self):
        self.assertEqual(set(self.sets), {'brushed_metal', 'grid_tile', 'wood_grain', 'woven_fabric', 'micro_noise'})
        for pattern, (_, maps) in self.sets.items():
            self.assertEqual(list(maps), ['base_color', 'normal', 'roughness', 'metallic', 'height', 'ao'])
            for name, item in maps.items():
                pixels = decode(item)
                self.assertEqual(pixels.shape, (64, 96, 3) if name in ('base_color', 'normal') else (64, 96))
                self.assertEqual(hashlib.sha256(pixels.tobytes()).hexdigest(), item.pixels_sha256)
            for name in ('base_color', 'normal', 'height'):
                self.assertGreater(np.ptp(decode(maps[name])), 8, (pattern, name))

    def test_pixels_are_the_recorded_ones(self):
        actual = {pattern: hashlib.sha256(''.join(item.pixels_sha256 for item in maps.values()).encode()).hexdigest()
                  for pattern, (_, maps) in self.sets.items()}
        self.assertEqual(actual, PIXELS)

    def test_same_recipe_gives_the_same_files_and_another_seed_does_not(self):
        for pattern, (_, maps) in self.sets.items():
            self.assertEqual(small(pattern)[1], maps)
            self.assertNotEqual(small(pattern, seed=6)[1]['base_color'].png, maps['base_color'].png)
            self.assertNotEqual(small(pattern, seed=5 + 2**16)[1]['base_color'].png, maps['base_color'].png)

    def test_result_does_not_depend_on_the_band_size(self):
        for rows in (1, 7, 64, 65):
            with mock.patch.object(proc, 'BAND_ROWS', rows):
                for pattern in ('wood_grain', 'woven_fabric'):
                    self.assertEqual(small(pattern)[1], self.sets[pattern][1], rows)

    def test_pattern_repeats_exactly_beyond_its_edges(self):
        rows, columns = np.arange(64), np.arange(96)
        for pattern, (spec, maps) in self.sets.items():
            field = proc._Field(np, spec)
            here = field.pattern(rows, columns)
            for down, right in ((64, 0), (0, 96), (-64, -96), (640, 960)):
                for first, second in zip(here, field.pattern(rows + down, columns + right)):
                    np.testing.assert_array_equal(first, second, pattern)
            self.assertEqual({item.edge_delta for item in maps.values()}, {0})

    def test_no_step_at_the_seam_is_larger_than_inside(self):
        # A texture that merely copies its first column would still jump here.
        for pattern in proc.PATTERNS:
            for seed in range(4):
                for name, item in small(pattern, seed=seed)[1].items():
                    for axis in (0, 1):
                        inside, seam = steps(decode(item), axis)
                        self.assertLessEqual(seam, inside, (pattern, seed, name, axis))

    def test_a_pattern_that_does_not_repeat_is_refused(self):
        original = proc._Field._cells
        for pattern in proc.PATTERNS:
            for broken in (96, 64):
                def stretched(position, cells, size):
                    return original(position, cells, size * 5 // 4 if size == broken else size)

                # With 64 rows per band, the row that repeats the first one needs a band of its own.
                with mock.patch.object(proc._Field, '_cells', staticmethod(stretched)), \
                        mock.patch.object(proc, 'BAND_ROWS', 64), self.assertRaises(RigError) as caught:
                    small(pattern)
                self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_SEAM')

    def test_normals_are_unit_vectors_that_point_out(self):
        steep = {pattern: small(pattern, tile_size_meters=1, parameters=dict(relief_meters=128 / 96))
                 for pattern in proc.PATTERNS}
        for pattern, (_, maps) in [*self.sets.items(), *steep.items()]:
            pixels = decode(maps['normal'])
            length = np.linalg.norm(pixels / 255 * 2 - 1, axis=-1)
            self.assertLessEqual(np.abs(length - 1).max(), .02, pattern)
            self.assertGreater(pixels[..., 2].min(), 128, pattern)

    def test_normals_follow_the_opengl_direction(self):
        _, maps = small('grid_tile', width=96, height=96,
                         parameters=dict(columns=1, rows=1, gap=.2, bevel=.2, relief_meters=.05))
        normal = decode(maps['normal']).astype(int)
        # On the left slope the surface rises to the right, so the normal leans left.
        self.assertLess(normal[48, 19, 0], 120)
        self.assertGreater(normal[48, 96 - 19, 0], 135)
        # On the upper slope it leans up in the image, which is positive green in OpenGL.
        self.assertGreater(normal[19, 48, 1], 135)
        self.assertLess(normal[96 - 19, 48, 1], 120)
        self.assertEqual(normal[48, 48].tolist(), [128, 128, 255])

    def test_slopes_come_from_real_sizes(self):
        _, first = small('micro_noise', tile_size_meters=.5, parameters=dict(relief_meters=.01))
        _, second = small('micro_noise', tile_size_meters=1, parameters=dict(relief_meters=.02))
        self.assertEqual(first['normal'].png, second['normal'].png)
        self.assertEqual(first['ao'].png, second['ao'].png)
        # The slope of a bevel is known: 1 cm of relief over 10 cm, steepest at 1.5 times the average.
        _, maps = small('grid_tile', width=512, height=512, tile_size_meters=1,
                        parameters=dict(columns=1, rows=1, gap=.2, bevel=.1, relief_meters=.01))
        lean = (decode(maps['normal'])[256, :256, 0].min() / 255 * 2 - 1)
        self.assertAlmostEqual(lean, -.15 / (1 + .15**2)**.5, delta=.006)

    def test_cavity_shading_darkens_joints_and_needs_relief(self):
        options = dict(columns=2, rows=2, gap=.04, bevel=.02, ao_radius=.0625)
        _, flat = small('grid_tile', parameters=dict(options, relief_meters=0))
        self.assertEqual(set(np.unique(decode(flat['ao']))), {255})
        self.assertEqual(np.unique(decode(flat['normal']).reshape(-1, 3), axis=0).tolist(), [[128, 128, 255]])
        joints = []
        for relief in (.01, .05):
            shade = decode(small('grid_tile', parameters=dict(options, relief_meters=relief))[1]['ao'])
            self.assertEqual(shade[16, 24], 255)
            joints.append(int(shade[16, 0]))
        self.assertLess(joints[1], joints[0])
        self.assertLess(joints[0], 255)

    def test_zero_cavity_radius_keeps_normals_and_leaves_all_texels_open(self):
        parameters = dict(columns=4, rows=4, relief_meters=.01)
        _, opened = small('grid_tile', width=64, height=64, parameters=dict(parameters, ao_radius=0))
        _, shaded = small('grid_tile', width=64, height=64, parameters=dict(parameters, ao_radius=.001))
        self.assertLess(decode(shaded['ao']).min(), 255)
        np.testing.assert_array_equal(decode(opened['ao']), np.full((64, 64), 255, dtype=np.uint8))
        self.assertGreater(np.ptp(decode(opened['normal'])[..., 0]), 0)
        self.assertEqual(opened['normal'].png, shaded['normal'].png)
        self.assertEqual(opened['height'].png, shaded['height'].png)

    def test_cavity_shading_matches_a_direct_calculation(self):
        parameters = dict(columns=1, rows=1, gap=.25, bevel=.0625, relief_meters=.0625, ao_radius=.0625)
        _, maps = small('grid_tile', width=64, height=64, tile_size_meters=1, parameters=parameters)
        # Texel (32, 6) is 2 texels from the slope. Rise over run in texels, horizon at 1, 2 and 4 texels.
        height = lambda column: max(0, min(1, (column - 8) / 4))
        height = (lambda raw: lambda column: raw(column) ** 2 * (3 - 2 * raw(column)))(height)
        slope = lambda unit: max((height(6 + step) - height(6)) * 4 / (step * unit) for step in (1, 2, 4))
        expected = (5 + 1 / (1 + slope(1)**2) + 2 / (1 + slope(2**.5)**2)) / 8
        self.assertEqual(decode(maps['ao'])[32, 6], round(expected * 255))

    def test_colors_and_ranges_follow_the_tone(self):
        low, high = [.02, .5, 1], [.9, .5, 0]
        options = dict(roughness_low=1, roughness_high=0, metallic_low=.2, metallic_high=1, contrast=0)
        # Without contrast, the bias alone sets the tone of the whole texture to 0 or 1.
        for bias, color, roughness, metallic, height in ((-1, low, 255, 51, 0), (1, high, 0, 255, 255)):
            _, maps = small('micro_noise', color_low=low, color_high=high, parameters=dict(options, bias=bias))
            codes = np.rint(linear_to_srgb(np.array(color, float)) * 255).tolist()
            self.assertEqual(np.unique(decode(maps['base_color']).reshape(-1, 3), axis=0).tolist(), [codes])
            for name, code in (('roughness', roughness), ('metallic', metallic), ('height', height)):
                self.assertEqual(np.unique(decode(maps[name])).tolist(), [code])

    def test_tone_one_preserves_high_endpoints_at_rounding_boundaries(self):
        boundary = proc._SRGB_THRESHOLDS[0]
        high = [np.nextafter(boundary, 0), boundary, np.nextafter(boundary, 1)]
        # The scalar endpoints scale to 25.5 and 76.5, both rounded to even.
        for low in (0, 1):
            spec, maps = small('micro_noise', color_low=[low] * 3, color_high=high,
                               parameters=dict(contrast=0, bias=1, roughness_low=low, roughness_high=.1,
                                               metallic_low=low, metallic_high=.3))
            for name, expected in (('base_color', [0, 1, 1]), ('roughness', 26), ('metallic', 76)):
                with self.subTest(low=low, name=name):
                    pixels = decode(maps[name])
                    np.testing.assert_array_equal(pixels, np.broadcast_to(expected, pixels.shape))
        self.assertNotEqual(spec['version'], '1.0.0')  # Earlier recipes can produce different pixels.

    def test_full_fiber_strength_ignores_the_rings(self):
        def wood(rings):
            spec = proc.recipe('wood_grain', width=96, height=64,
                               parameters=dict(rings=rings, fibers=12, fiber_strength=1))
            return proc._Field(np, spec).pattern(np.arange(64), np.arange(96))

        for first, second in zip(wood(1), wood(5)):
            np.testing.assert_array_equal(first, second)

    def test_first_synthesis_ignores_decimal_traps(self):
        _, expected = proc.synthesize('grid_tile')
        with localcontext() as context:
            context.traps[Inexact] = True
            # Load a fresh module so earlier tests cannot warm any conversion cache.
            fresh = runpy.run_path(proc.__file__)
            _, actual = fresh['synthesize']('grid_tile')
        self.assertEqual({key: item.pixels_sha256 for key, item in actual.items()},
                         {key: item.pixels_sha256 for key, item in expected.items()})

    def test_srgb_thresholds_match_the_inverse_curve(self):
        expected = []
        with localcontext(Context(prec=80, traps=[])):
            for code in range(1, 256):
                encoded = Decimal(2 * code - 1) / 510
                if encoded <= Decimal('0.04045'):
                    linear = encoded / Decimal('12.92')
                else:
                    linear = ((encoded + Decimal('0.055')) / Decimal('1.055')) ** Decimal('2.4')
                expected.append(float(linear))
        self.assertEqual(proc._SRGB_THRESHOLDS, tuple(expected))

    def test_srgb_threshold_ties_take_the_higher_code(self):
        for code in (1, 10, 11, 128, 255):
            boundary = proc._SRGB_THRESHOLDS[code - 1]
            color = [np.nextafter(boundary, 0), boundary, np.nextafter(boundary, 1)]
            _, maps = small('grid_tile', color_low=color, color_high=color)
            self.assertEqual(decode(maps['base_color'])[0, 0].tolist(), [code - 1, code, code])

    def test_srgb_codes_match_the_shared_conversion(self):
        values = np.linspace(0, 1, 100_003)
        codes = np.searchsorted(proc._SRGB_THRESHOLDS, values, side='right')
        np.testing.assert_array_equal(codes, np.rint(linear_to_srgb(values) * 255))

    def test_weave_follows_over_under_and_step(self):
        # One texel at the middle of each crossing; threads are 8 texels wide.
        def tops(**parameters):
            _, maps = proc.synthesize('woven_fabric', width=64, height=64, color_low=(0, 0, 0), color_high=(1, 1, 1),
                                      parameters=dict(warp_threads=8, weft_threads=8, variation=0, **parameters))
            return (decode(maps['base_color'])[4::8, 4::8, 0] == 255).astype(int)

        plain, twill = tops(over=1, under=1), tops(over=3, under=1)
        self.assertEqual(plain[0].tolist(), [1, 0] * 4)
        np.testing.assert_array_equal(plain[1], 1 - plain[0])
        self.assertEqual(twill[0].tolist(), [1, 1, 1, 0] * 2)
        for row in range(7):
            np.testing.assert_array_equal(twill[row + 1], np.roll(twill[row], 1))

        shifted = tops(over=3, under=1, step=2)
        for row in range(8):
            np.testing.assert_array_equal(shifted[row], np.roll(twill[0], 2 * row))

    def test_pattern_help_describes_crossings_and_minimum_bevel(self):
        patterns = proc.patterns()['patterns']
        weave = patterns['woven_fabric']['parameters']
        for name in ('over', 'under', 'step'):
            self.assertIn('weft row', weave[name]['meaning'])
        self.assertIn('one texel', patterns['grid_tile']['parameters']['bevel']['meaning'])

    def test_layers_too_fine_to_draw_are_left_out(self):
        fine = dict(cells=8, contrast=1)
        _, five = small('micro_noise', width=32, height=32, parameters=dict(fine, octaves=2))
        _, eight = small('micro_noise', width=32, height=32, parameters=dict(fine, octaves=8))
        ranges = [np.ptp(decode(item['height']).astype(int)) for item in (five, eight)]
        self.assertGreater(ranges[1], 0)
        # Their average remains, so the visible part only gets weaker.
        self.assertLess(ranges[1], ranges[0])


class RecipeTests(unittest.TestCase):
    def refuses(self, code, pattern='micro_noise', **options):
        with self.assertRaises(RigError) as caught:
            proc.recipe(pattern, **options)
        self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_' + code, options)
        return caught.exception.report

    def test_equal_recipes_have_one_spelling(self):
        first = proc.recipe('micro_noise', seed=3, parameters=dict(cells=8.0, bias=-0.0, contrast=2))
        second = proc.recipe('micro_noise', seed=3.0, width=512.0, parameters=dict(cells=8, bias=0, contrast=2.0))
        self.assertEqual(proc.recipe_text(first), proc.recipe_text(second))

    def test_a_recipe_can_be_used_again(self):
        spec, maps = small('wood_grain')
        again = {key: value for key, value in json.loads(proc.recipe_text(spec)).items()
                 if key not in ('generator', 'version')}
        self.assertEqual(proc.synthesize(**again), (spec, maps))

    def test_defaults_are_valid_up_to_the_largest_size(self):
        for pattern in proc.PATTERNS:
            for size in (512, 1024, 2048, 4096):
                self.assertEqual(proc.recipe(pattern, width=size, height=size)['width'], size)

    def test_minimum_size_is_16_texels_on_each_axis(self):
        spec, maps = small('micro_noise', width=16, height=16)
        self.assertEqual((spec['width'], spec['height']), (16, 16))
        self.assertEqual(decode(maps['height']).shape, (16, 16))
        self.refuses('NUMBER', width=15, height=16, parameters=dict(cells=1))
        self.refuses('NUMBER', width=16, height=15, parameters=dict(cells=1))

    def test_bad_numbers_are_refused(self):
        for value in (float('nan'), float('inf'), -float('inf'), 10**400, -10**400, True, None, '8', [8], 8.5, 0, 4097):
            self.refuses('NUMBER', width=value)
            self.refuses('NUMBER', height=value)
        for value in (-1, 2**32, .5, float('nan'), False):
            self.refuses('NUMBER', seed=value)
        for value in (0, -1, float('nan'), 1e5):
            self.refuses('NUMBER', tile_size_meters=value)
        for name, item in proc.PATTERNS['micro_noise'].parameters.items():
            for value in (float('nan'), item.minimum - 1, item.maximum + 1, 10**400, 'x', True):
                self.assertEqual(self.refuses('NUMBER', parameters={name: value})['asset'], name)
        for value in ('red', [1, 1], 5):
            self.assertEqual(self.refuses('COLOR', color_low=value)['asset'], 'color_low')
        for value in ([0, 0, 1.1], [0, 0, float('nan')], [0, 0, None]):
            self.assertEqual(self.refuses('NUMBER', color_high=value)['asset'], 'color_high')

    def test_unknown_names_are_refused_without_repeating_them(self):
        for value in ('secret-name', None, ['wood_grain'], {}):
            self.assertNotIn('secret', json.dumps(self.refuses('PATTERN', value)))
        for value in ({'secret-name': 1}, {5: 1}, {'rings': 4}, [], 'cells'):
            self.assertNotIn('secret', json.dumps(self.refuses('PARAMETER', parameters=value)))

    def test_grid_reserves_at_least_one_texel_per_bevel(self):
        for width in (16, 32):
            for bevel in (0, .001):
                for gap in (2 / width, 3 / width):
                    self.refuses('GAP', 'grid_tile', width=width, height=16,
                                 parameters=dict(gap=gap, bevel=bevel))
                _, maps = proc.synthesize('grid_tile', width=width, height=16,
                                          parameters=dict(gap=1 / width, bevel=bevel))
                self.assertEqual(decode(maps['height']).max(), 255)

    def test_grid_has_a_sample_on_every_flat_top(self):
        # At five texels per tile the center lies halfway between samples.
        # A 2.5 texel joint and two one-texel bevels leave only half a texel.
        for width, height in ((20, 32), (32, 20), (20, 20)):
            with self.subTest(width=width, height=height):
                self.refuses('GAP', 'grid_tile', width=width, height=height,
                             parameters=dict(gap=2.5 / width, bevel=0))
                _, maps = proc.synthesize('grid_tile', width=width, height=height,
                                          parameters=dict(gap=2 / width, bevel=0))
                tiles = decode(maps['height']).reshape(4, height // 4, 4, width // 4)
                self.assertTrue((tiles.max(axis=(1, 3)) == 255).all())

    def test_impossible_layouts_are_refused(self):
        self.refuses('RESOLUTION', width=64, height=512, parameters=dict(cells=17))
        self.refuses('RESOLUTION', width=512, height=64, parameters=dict(cells=17))
        self.refuses('RESOLUTION', 'woven_fabric', width=512, height=32)
        self.refuses('GAP', 'grid_tile', parameters=dict(gap=.25))
        self.refuses('GAP', 'grid_tile', width=512, height=128, parameters=dict(rows=8, gap=.03))
        self.refuses('REPEAT', 'woven_fabric', parameters=dict(over=2, under=1))
        self.refuses('REPEAT', 'woven_fabric', parameters=dict(warp_threads=18, weft_threads=16, over=2, under=1))
        self.refuses('REPEAT', 'woven_fabric', parameters=dict(warp_threads=16, weft_threads=18, over=2, under=1))
        # A step can close a weave whose thread count alone would not.
        proc.recipe('woven_fabric', parameters=dict(warp_threads=18, weft_threads=16, over=2, under=1, step=3))
        # At most 128 texels of relief; one texel here is 1/512 m.
        self.refuses('RELIEF', tile_size_meters=1, parameters=dict(relief_meters=.2501))
        proc.recipe('micro_noise', tile_size_meters=1, parameters=dict(relief_meters=.25))


class RecordTests(unittest.TestCase):
    def test_skill_links_to_both_pbr_guides_once(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        foundations = skill.split('## 3D document foundations\n', 1)[1].split('\n## ', 1)[0]
        for guide in ('pbr-material-presets.md', 'lookdev-procedural-textures.md'):
            with self.subTest(guide=guide):
                self.assertEqual(foundations.count(f'](references/{guide})'), 1)

    def test_records_match_the_files_and_name_the_recipe(self):
        spec, maps = small('woven_fabric')
        records = proc.texture_records(spec, maps, 'canvas', folder='textures/canvas', created_at=TIME)
        expected = {
            'base_color': ('base-color', 'srgb', 3),
            'normal': ('normal', 'data', 3),
            'roughness': ('roughness', 'data', 1),
            'metallic': ('metallic', 'data', 1),
            'height': ('height', 'data', 1),
            'ao': ('occlusion', 'data', 1),
        }
        self.assertEqual(records.keys(), expected.keys())
        for name, record in records.items():
            decoded = verify_texture_document(record, maps[name].png)
            self.assertEqual((decoded.width, decoded.height), (96, 64))
            self.assertEqual(record['file']['path'], 'textures/canvas/' + name + '.png')
            self.assertEqual((record['role'], record['encoding'], record['channels']), expected[name])
            self.assertEqual((record['wrap'], record['filter']), ('repeat', 'mipmap'))
            self.assertEqual(json.loads(record['description']), spec)
            digest = hashlib.sha256(record['description'].encode('utf-8')).hexdigest()
            self.assertEqual(maps[name].recipe_sha256, digest)
            self.assertEqual(record['provenance']['source_hashes'], [digest])
            self.assertEqual(record['provenance']['license'], dict(
                identifier='NOASSERTION', source='No license was stated for this texture set.'))
        self.assertEqual(records['normal']['normal_orientation'], 'opengl-positive-y')
        self.assertEqual(records, proc.texture_records(spec, maps, 'canvas', folder='textures/canvas', created_at=TIME))

    def test_a_material_can_use_every_map(self):
        spec, maps = small('brushed_metal')
        records = proc.texture_records(spec, maps, 'steel', folder='textures', created_at=TIME)
        documents = {name: canonical_bytes(record) for name, record in records.items()}
        references = {name: dict(id=record['id'], version=record['version'], kind='texture3d',
                                 path='records/' + name + '.json', sha256=hashlib.sha256(documents[name]).hexdigest())
                      for name, record in records.items()}
        slots = {slot: dict(texture=references[name], texcoord=0, scale=[1, 1, 1], offset=[0, 0, 0], rotation_radians=0,
                            channels='rgb' if slot in ('base_color', 'normal') else 'r',
                            strength=spec['parameters']['relief_meters'] if slot == 'height' else 1)
                 for slot, name in (('base_color', 'base_color'), ('normal', 'normal'), ('roughness', 'roughness'),
                                    ('metallic', 'metallic'), ('height', 'height'), ('occlusion', 'ao'))}
        material = dict(schema_version=1, id='steel', version='1.0.0', kind='material3d', capabilities=[],
                        dependencies=list(references.values()), provenance=records['ao']['provenance'],
                        validation_status='unvalidated', workflow='metallic-roughness', surface=default_surface(),
                        texture_slots=slots, variants={}, render_policy=dict(
                            strict=True, allow_approximations=False, fallback='reject', required_features=[]))
        library = Registry([(reference['path'], documents[name]) for name, reference in references.items()] +
                           [('steel.json', canonical_bytes(material))],
                           payloads={record['file']['path']: maps[name].png for name, record in records.items()})
        effective = library.effective_material(library.reference('steel', '1.0.0'))
        self.assertEqual(set(effective['texture_slots']), set(slots))

    def test_records_require_the_recipe_used_for_each_map(self):
        spec, maps = small('micro_noise')
        _, other = small('micro_noise', seed=6)
        self.assertEqual(maps['metallic'].png, other['metallic'].png)
        with self.assertRaises(RigError):
            proc.texture_records(spec, dict(maps, metallic=other['metallic']), 'stone')

    def test_records_reject_a_different_map_from_the_same_recipe(self):
        spec, maps = small('grid_tile')
        maps['height'] = maps['metallic']
        with self.assertRaises(RigError):
            proc.texture_records(spec, maps, 'tiles')

    def test_records_hide_unknown_map_keys(self):
        spec, maps = small('grid_tile')
        private_key = 'private-folder/ao.png'
        maps[private_key] = maps.pop('ao')
        try:
            proc.texture_records(spec, maps, 'tiles')
        except RigError as error:
            self.assertEqual(error.report['code'], 'PROC_TEXTURE_MAP')
            for text in (str(error), json.dumps(error.report), traceback.format_exc()):
                self.assertNotIn('private-folder', text)
        else:
            self.fail('Accepted an unknown map key')

    def test_records_require_the_whole_set(self):
        spec, maps = small('grid_tile')
        del maps['ao']
        for incomplete in (maps, {}):
            with self.assertRaises(RigError):
                proc.texture_records(spec, incomplete, 'tiles')

    def test_records_reject_a_seed_changed_after_synthesis(self):
        spec, maps = small('micro_noise')
        spec['seed'] = 6
        with self.assertRaises(RigError):
            proc.texture_records(spec, maps, 'stone')

    def test_dimensions_come_from_the_recorded_recipe(self):
        spec, maps = small('grid_tile')
        original = proc.recipe_text

        def change_after_serialization(value):
            description = original(value)
            value['width'] = 42
            return description

        with mock.patch.object(proc, 'recipe_text', change_after_serialization):
            records = proc.texture_records(spec, maps, 'tiles')
        for record in records.values():
            self.assertEqual(record['width'], json.loads(record['description'])['width'])

    def test_bad_record_details_are_refused_without_repeating_them(self):
        spec, maps = small('grid_tile')
        for code, options in (
                ('NAME', dict(name='../secret')), ('NAME', dict(name='')), ('NAME', dict(name='a' * 101)),
                ('NAME', dict(name='secret\n')), ('NAME', dict(name=None)),
                ('PATH', dict(folder='../secret')), ('PATH', dict(folder='/secret')), ('PATH', dict(folder='secret/')),
                ('PATH', dict(folder='C:/secret')), ('PATH', dict(folder=None)),
                ('TIME', dict(created_at='secret')), ('TIME', dict(created_at=TIME + '\n')),
                ('TEXT', dict(license_id='')), ('TEXT', dict(license_source='secret\x00')),
                ('TEXT', dict(attribution='secret\ud800')), ('TEXT', dict(attribution=5))):
            with self.assertRaises(RigError) as caught:
                proc.texture_records(spec, maps, **{'name': 'tiles', 'created_at': TIME, **options})
            self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_' + code, options)
            self.assertNotIn('secret', json.dumps(caught.exception.report))
            self.assertNotIn('secret', ''.join(traceback.format_exception(caught.exception)))

    def test_record_path_limit_includes_the_filename(self):
        spec, maps = small('grid_tile')
        prefix = 'private-folder/'
        folder = prefix + 'a' * (4096 - len('/base_color.png') - len(prefix))
        records = proc.texture_records(spec, maps, 'tiles', folder=folder, created_at=TIME)
        self.assertEqual(len(records['base_color']['file']['path']), 4096)
        with self.assertRaises(RigError) as caught:
            proc.texture_records(spec, maps, 'tiles', folder=folder + 'a', created_at=TIME)
        self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_PATH')
        self.assertNotIn(prefix, json.dumps(caught.exception.report))
        self.assertNotIn(prefix, ''.join(traceback.format_exception(caught.exception)))

    def test_invalid_calendar_time_is_refused_without_repeating_it(self):
        spec, maps = small('grid_tile')
        invalid = '2026-13-01T12:00:00Z'
        with self.assertRaises(RigError) as caught:
            proc.texture_records(spec, maps, 'tiles', created_at=invalid)
        self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_TIME')
        self.assertNotIn(invalid, json.dumps(caught.exception.report))
        self.assertNotIn(invalid, ''.join(traceback.format_exception(caught.exception)))


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='private-folder-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / 'set'

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = proc.main(list(args))
        return status, json.loads((errors if status else output).getvalue())

    def generate(self, *extra, output=None):
        return self.run_cli('generate', '--pattern', 'grid_tile', '--output', str(output or self.output),
                            '--name', 'tiles', '--width', '96', '--height', '64', '--created-at', TIME, *extra)

    def rejects(self, code, *extra, output=None):
        before = sorted(path.name for path in self.root.iterdir())
        status, result = self.generate(*extra, output=output)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        for hidden in ('private-folder', 'secret'):
            self.assertNotIn(hidden, json.dumps(result))
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), before)

    def assert_outputs_and_empty_wrappers(self, *outputs):
        wrappers = set(self.root.glob('.textures-*'))
        self.assertEqual(set(self.root.iterdir()), wrappers | set(outputs))
        for wrapper in wrappers:
            self.assertEqual(list(wrapper.iterdir()), [])

    def test_generate_writes_a_complete_set(self):
        status, result = self.generate('--parameter', 'columns=2', '--parameter', 'rows=2', '--seed', '9',
                                       '--tile-size-meters', '0.75',
                                       '--color-low', '0,0,0', '--color-high', '1,1,1', '--license', 'CC0-1.0',
                                       '--license-source', 'Chosen by the author', '--attribution', 'Example')
        self.assertEqual(status, 0, result)
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         sorted(name + suffix for name in proc.MAPS for suffix in ('.json', '.png')))
        self.assert_outputs_and_empty_wrappers(self.output)
        self.assertEqual(result['recipe'], proc.recipe(
            'grid_tile', width=96, height=64, seed=9, tile_size_meters=.75,
            parameters=dict(columns=2, rows=2), color_low=(0, 0, 0), color_high=(1, 1, 1)))
        for name, item in result['maps'].items():
            record = json.loads((self.output / item['record']).read_bytes())
            verify_texture_document(record, (self.output / record['file']['path']).read_bytes())
            self.assertEqual((record['file'], record['id']), (item['file'], 'tiles-' + proc.MAPS[name].role))
            self.assertEqual(record['provenance']['license'],
                             dict(identifier='CC0-1.0', source='Chosen by the author'))
            self.assertEqual(record['provenance']['attribution'], 'Example')
            self.assertEqual(record['provenance']['created_at'], TIME)
            self.assertEqual(item['edge_delta'], 0)
        self.assertNotIn('private-folder', json.dumps(result))
        self.assertEqual(self.generate(output=self.root / 'other')[0], 0)

    def test_license_without_source_credits_the_caller(self):
        status, result = self.generate('--license', 'CC0-1.0')
        self.assertEqual(status, 0, result)
        for name in proc.MAPS:
            record = json.loads((self.output / (name + '.json')).read_bytes())
            self.assertEqual(record['provenance']['license'],
                             dict(identifier='CC0-1.0', source='License supplied by the caller.'))

    def test_write_requires_exactly_six_pairs(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        for target in ('maps', 'records', 'both'):
            for extra in (False, True):
                with self.subTest(target=target, extra=extra):
                    images, docs = maps.copy(), records.copy()
                    for label, items in (('maps', images), ('records', docs)):
                        if target in (label, 'both'):
                            if extra:
                                items['extra'] = items['ao']
                            else:
                                del items['ao']
                    with self.assertRaises(RigError):
                        proc.write_set(self.root / f"{target}-{extra}", images, docs)
                    self.assertEqual(list(self.root.iterdir()), [])

    def test_map_metadata_cannot_be_reassigned(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        _, other = small('grid_tile', seed=6)
        height, metal = maps['height'], maps['metallic']
        for label, item in (
                ('key', metal._replace(key='height')),
                ('recipe', other['height']._replace(recipe_sha256=height.recipe_sha256)),
                ('file', height._replace(png=metal.png, png_sha256=metal.png_sha256)),
                ('pixels', height._replace(pixels_sha256=metal.pixels_sha256)),
                ('seam', height._replace(edge_delta=1))):
            images = dict(maps, height=item)
            docs = dict(records, height=dict(records['height'], file=dict(
                records['height']['file'], sha256=item.png_sha256, bytes=len(item.png))))
            with self.subTest(label=label, api='records'), self.assertRaises(RigError):
                proc.texture_records(spec, images, 'tiles')
            with self.subTest(label=label, api='write'), self.assertRaises(RigError):
                proc.write_set(self.root / label, images, docs)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_inputs_fail_without_quoting_private_values(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        private = 'private-folder/tiles'
        invalid = dict(maps, base_color=private)
        for label, call in (
                ('map', lambda: proc.texture_records(spec, invalid, 'tiles')),
                ('writer', lambda: proc.write_set(self.output, invalid, records)),
                ('recipe', lambda: proc.texture_records(dict(spec, seed=10**5000), maps, 'tiles')),
                ('record', lambda: proc.write_set(self.output, maps, dict(
                    records, ao=dict(records['ao'], width=10**5000, id=private)))),
                ('path', lambda: proc.write_set(private.encode(), maps, records))):
            with self.subTest(label=label):
                try:
                    call()
                except RigError as error:
                    for text in (str(error), json.dumps(error.report), traceback.format_exc()):
                        self.assertNotIn(private, text)
                else:
                    self.fail('Expected invalid input to be refused')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_records_reject_changed_png_with_original_map_identity(self):
        spec, maps = small('grid_tile')
        maps['height'] = maps['height']._replace(png=maps['metallic'].png)
        with self.assertRaises(RigError):
            proc.texture_records(spec, maps, 'tiles')

    def test_write_rejects_changed_png_even_with_updated_file_hash(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        maps['height'] = maps['height']._replace(png=maps['metallic'].png)
        records['height']['file'] = dict(records['metallic']['file'], path='height.png')
        with self.assertRaises(RigError):
            proc.write_set(self.output, maps, records)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.name == 'posix', 'Windows pins ancestors against moves')
    def test_parent_replacement_before_writes_cannot_redirect_the_set(self):
        parent, moved = self.root / 'parent', self.root / 'moved'
        parent.mkdir()
        stage = atomic_publish.private_stage_fd

        @contextlib.contextmanager
        def move_parent(*args, **kwargs):
            with stage(*args, **kwargs) as descriptor:
                parent.rename(moved)
                parent.mkdir()
                yield descriptor

        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        with mock.patch.object(atomic_publish, 'private_stage_fd', move_parent):
            proc.write_set(parent / 'set', maps, records)
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(len(list((moved / 'set').iterdir())), 12)

    @unittest.skipUnless(os.name == 'posix', 'Windows pins the wrapper against moves')
    def test_replaced_wrapper_cannot_redirect_publication(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        publish = atomic_publish.rename_no_replace_at

        def replace_wrapper(*args):
            wrapper, = self.root.glob('.textures-*')
            wrapper.rename(self.root / 'moved')
            (wrapper / 'set').mkdir(parents=True)
            publish(*args)
            self.assertTrue((wrapper / 'set').is_dir())

        with mock.patch.object(atomic_publish, 'rename_no_replace_at', replace_wrapper):
            proc.write_set(self.output, maps, records)
        for key, item in maps.items():
            self.assertEqual((self.output / (key + '.png')).read_bytes(), item.png)
            self.assertEqual((self.output / (key + '.json')).read_bytes(), canonical_bytes(records[key]))

    def test_write_rejects_a_substituted_map_even_with_matching_file_metadata(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        maps['height'] = maps['metallic']
        records['height']['file'] = dict(records['metallic']['file'], path='height.png')
        with self.assertRaises(RigError):
            proc.write_set(self.output, maps, records)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_write_rejects_a_matching_pair_from_another_recipe(self):
        spec, maps = small('micro_noise')
        records = proc.texture_records(spec, maps, 'stone')
        other, images = small('micro_noise', seed=6)
        docs = proc.texture_records(other, images, 'stone')
        with self.assertRaises(RigError):
            proc.write_set(self.output, dict(maps, height=images['height']), dict(records, height=docs['height']))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_write_rejects_an_identical_png_from_another_recipe(self):
        spec, maps = small('micro_noise')
        records = proc.texture_records(spec, maps, 'stone')
        _, other = small('micro_noise', seed=6)
        self.assertEqual(maps['metallic'].png, other['metallic'].png)
        with self.assertRaises(RigError):
            proc.write_set(self.output, dict(maps, metallic=other['metallic']), records)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_write_requires_the_original_description_and_source_hash(self):
        spec, maps = small('micro_noise')
        records = proc.texture_records(spec, maps, 'stone')
        ao = records['ao']
        description = proc.recipe_text(dict(spec, seed=6))
        provenance = dict(ao['provenance'], source_hashes=[hashlib.sha256(description.encode()).hexdigest()])
        for label, changed in (
                ('missing', {key: value for key, value in ao.items() if key != 'description'}),
                ('description', dict(ao, description=description)),
                ('source', dict(ao, provenance=provenance)),
                ('both', dict(ao, description=description, provenance=provenance))):
            with self.subTest(label=label):
                with self.assertRaises(RigError):
                    proc.write_set(self.root / label, maps, dict(records, ao=changed))
                self.assertEqual(list(self.root.iterdir()), [])

    def test_write_rejects_mixed_record_folders_without_publishing(self):
        spec, maps = small('wood_grain')
        for folder, other, key in (('textures/oak', 'textures/ash', 'ao'),
                                   ('', 'textures/oak', 'base_color'),
                                   ('textures/oak', '', 'height')):
            with self.subTest(folder=folder, other=other, key=key):
                records = proc.texture_records(spec, maps, 'oak', folder=folder, created_at=TIME)
                records[key] = proc.texture_records(spec, maps, 'oak', folder=other, created_at=TIME)[key]
                with self.assertRaises(RigError) as caught:
                    proc.write_set(self.root / key, maps, records)
                self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_RECORD')
                self.assertEqual(list(self.root.iterdir()), [])

    def test_write_rejects_inconsistent_record_metadata(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles', created_at=TIME)
        ao = records['ao']
        for index, (field, value) in enumerate((
                ('id', records['height']['id']), ('id', 'other-occlusion'),
                ('version', '2.0.0'), ('wrap', 'clamp'), ('filter', 'nearest'),
                ('provenance', dict(ao['provenance'], license=dict(identifier='CC0-1.0', source='Example'))),
                ('dependencies', [dict(id='missing', kind='texture3d', version='1.0.0',
                                       path='missing.json', sha256='0' * 64)]))):
            with self.subTest(field=field, value=value), self.assertRaises(RigError):
                docs = dict(records, ao=dict(ao, **{field: value}))
                proc.write_set(self.root / str(index), maps, docs)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_write_requires_procedural_provenance_even_when_all_records_agree(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        for field, value in (('origin', 'import'), ('tool', 'other')):
            docs = {key: dict(record, provenance=dict(record['provenance'], **{field: value}))
                    for key, record in records.items()}
            with self.subTest(field=field), self.assertRaises(RigError):
                proc.write_set(self.root / field, maps, docs)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_writer_publishes_the_record_bytes_it_verified(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        expected = canonical_bytes(records['ao'])

        def change_after_verification(record, *args, **kwargs):
            result = verify_texture_document(record, *args, **kwargs)
            if record['role'] == 'occlusion':
                records['ao']['file']['sha256'] = '0' * 64
            return result

        with mock.patch('lookdev_textures.verify_texture_document', change_after_verification):
            proc.write_set(self.output, maps, records)
        self.assertEqual(records['ao']['file']['sha256'], '0' * 64)
        self.assertEqual((self.output / 'ao.json').read_bytes(), expected)

    def test_write_checks_records_against_the_pngs(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles', folder='textures/tiles')
        other = proc.texture_records(*small('grid_tile', seed=6), 'tiles')
        ao = records['ao']
        for label, docs in (
                ('seed', other),
                ('digest', dict(records, ao=dict(ao, file=dict(ao['file'], sha256='0' * 64)))),
                ('length', dict(records, ao=dict(ao, file=dict(ao['file'], bytes=1)))),
                ('path', dict(records, ao=dict(ao, file=dict(ao['file'], path='other.png')))),
                ('role', dict(records, ao=dict(ao, role='height'))),
                ('width', dict(records, ao=dict(ao, width=42)))):
            with self.subTest(label=label):
                with self.assertRaises(RigError):
                    proc.write_set(self.root / label, maps, docs)
                self.assertEqual(list(self.root.iterdir()), [])
        proc.write_set(self.output, maps, records)
        self.assertEqual(len(list(self.output.iterdir())), 12)

    def test_generate_uses_the_default_recipe(self):
        status, result = self.run_cli('generate', '--pattern', 'grid_tile', '--output', str(self.output),
                                      '--name', 'tiles')
        self.assertEqual(status, 0, result)
        self.assertEqual(result['recipe'], proc.recipe('grid_tile', width=512, height=512, seed=0))

    def test_an_existing_output_is_kept(self):
        self.output.mkdir()
        self.rejects('PROC_TEXTURE_EXISTS')
        self.output.rmdir()
        self.output.write_bytes(b'mine')
        self.rejects('PROC_TEXTURE_EXISTS')
        self.assertEqual(self.output.read_bytes(), b'mine')

    def test_a_folder_that_appears_meanwhile_is_kept(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        if os.name == 'nt':
            from atomic_windows import PrivateStage
            owner, method = PrivateStage, 'publish_to'
        else:
            owner, method = atomic_publish, 'rename_no_replace_at'
        publish = getattr(owner, method)

        def late(*args):
            destination = self.root / args[-1]
            destination.mkdir()
            (destination / 'mine').write_bytes(b'mine')
            publish(*args)

        with mock.patch.object(owner, method, late):
            status, result = self.generate()
            other = self.root / 'other'
            with self.assertRaises(RigError) as caught:
                proc.write_set(other, maps, records)
        self.assertEqual((status, result['error']['code']), (2, 'PROC_TEXTURE_IO'), result)
        self.assertNotIn('private-folder', json.dumps(result))
        self.assertEqual(caught.exception.report['code'], 'PROC_TEXTURE_IO')
        self.assertNotIn('private-folder', ''.join(traceback.format_exception(caught.exception)))
        for destination in (self.output, other):
            self.assertEqual([path.name for path in destination.iterdir()], ['mine'])
            self.assertEqual((destination / 'mine').read_bytes(), b'mine')
        self.assert_outputs_and_empty_wrappers(self.output, other)

    def test_output_preflight_and_staging_errors_hide_paths(self):
        spec, maps = small('grid_tile')
        records = proc.texture_records(spec, maps, 'tiles')
        staging = 'windows_private_stage' if os.name == 'nt' else 'private_stage_fd'
        for owner, method in ((Path, 'is_dir'), (os.path, 'lexists'), (atomic_publish, staging)):
            with self.subTest(method=method):
                failure = OSError(errno.EACCES, 'Permission denied', str(self.output))
                with mock.patch.object(owner, method, side_effect=failure), self.assertRaises(RigError) as caught:
                    proc.write_set(self.output, maps, records)
                error = caught.exception
                self.assertEqual(error.report['code'], 'PROC_TEXTURE_IO')
                self.assertEqual(str(error), 'Permission denied')
                self.assertNotIn('private-folder', json.dumps(error.report))
                self.assertNotIn('private-folder', ''.join(traceback.format_exception(error)))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_filesystem_error_detail_cannot_expose_a_path(self):
        failure = OSError(errno.EACCES, 'Denied access to ' + str(self.output))
        with mock.patch.object(proc, '_publish_files', side_effect=failure):
            self.rejects('PROC_TEXTURE_IO')

    def test_bad_output_locations_are_refused(self):
        (self.root / 'file').write_bytes(b'')
        for output in (self.root / 'secret/set', self.root / 'file/set', self.root / '..'):
            self.rejects('PROC_TEXTURE_OUTPUT', output=output)
        with self.assertRaises(RigError):
            proc.write_set('secret\0', {}, {})

    if os.name == 'posix':
        def test_links_are_never_followed_or_replaced(self):
            loop, dangling = self.root / 'loop', self.root / 'dangling'
            loop.symlink_to(loop)
            dangling.symlink_to(self.root / 'missing')
            for output in (loop, dangling):
                self.rejects('PROC_TEXTURE_EXISTS', output=output)
            self.rejects('PROC_TEXTURE_OUTPUT', output=loop / 'set')
            self.assertTrue(loop.is_symlink() and dangling.is_symlink())

    def test_bad_arguments_are_refused_without_repeating_them(self):
        for code, *extra in (
                ('PARAMETER', '--parameter', 'secret=1'), ('ARGUMENT', '--parameter', 'secret'),
                ('ARGUMENT', '--parameter', 'gap=secret'), ('NUMBER', '--parameter', 'gap=nan'),
                ('ARGUMENT', '--parameter', 'gap=.1', '--parameter', 'gap=.1'), ('PATTERN', '--pattern', 'secret'),
                ('COLOR', '--color-low', 'secret'), ('COLOR', '--color-high', '1,1'),
                ('NUMBER', '--color-low', '1,1,inf'),
                ('NAME', '--name', '../secret'), ('TIME', '--created-at', 'secret'), ('NUMBER', '--width', '5000')):
            self.rejects('PROC_TEXTURE_' + code, *extra)

    def test_argument_parser_errors_are_json_and_hide_input(self):
        self.rejects('PROC_TEXTURE_ARGUMENT', '--width', 'secret')
        self.rejects('PROC_TEXTURE_ARGUMENT', '--secret')

    def test_missing_libraries_are_reported(self):
        for library in ('numpy', 'PIL'):
            blocked = self.root / library
            blocked.mkdir()
            (blocked / (library + '.py')).write_text('raise ModuleNotFoundError("absent")\n', encoding='utf-8')
            path = os.pathsep.join(filter(None, (str(blocked), os.environ.get('PYTHONPATH'))))

            def run(*args):
                return subprocess.run([sys.executable, str(ROOT / 'scripts/lookdev_procedural_textures.py'), *args],
                                      capture_output=True, text=True, timeout=60, env=dict(os.environ, PYTHONPATH=path))

            result = run('generate', '--pattern', 'grid_tile', '--name', 'tiles', '--output', str(self.output))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'PROC_TEXTURE_DEPENDENCY')
            self.assertFalse(self.output.exists())
            listing = run('patterns')
            self.assertEqual(listing.returncode, 0, listing.stderr)
            self.assertEqual(set(json.loads(listing.stdout)['patterns']), set(proc.PATTERNS))


class ProceduralTexturesTests(unittest.TestCase):
    def test_fixture_from_checkout_root(self):
        # Ignore PYTHONPATH and start without this test module's sys.path change.
        code = """
from scripts.lookdev_procedural_textures import generate_texture_set
fixture = generate_texture_set('brushed_metal', width=16, height=16)
print(*sorted(fixture['maps']))
"""
        result = subprocess.run([sys.executable, '-E', '-c', code], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ['ao', 'base_color', 'height', 'metallic', 'normal', 'roughness'])

    def test_decoded_maps_and_contracts(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            with self.subTest(kind=kind):
                result = proc.generate_texture_set(kind, width=79, height=65, seed=17)
                self.assertEqual(set(result['maps']), {'base_color', 'height', 'normal', 'metallic', 'roughness', 'ao'})
                for name, payload in result['maps'].items():
                    doc = result['documents'][name]
                    validate_resource(doc)
                    verify_texture_document(doc, payload)
                    self.assertEqual(doc['file']['sha256'], hashlib.sha256(payload).hexdigest())
                    self.assertEqual(doc['file']['bytes'], len(payload))
                    with Image.open(io.BytesIO(payload)) as image:
                        self.assertEqual(image.size, (79, 65))
                        self.assertEqual(image.mode, 'RGBA' if name == 'base_color' else 'RGB' if name == 'normal' else 'L')
                        pixels = np.array(image)
                    np.testing.assert_array_equal(pixels[0], pixels[-1])
                    np.testing.assert_array_equal(pixels[:, 0], pixels[:, -1])
                    self.assertEqual(doc['encoding'], 'srgb' if name == 'base_color' else 'data')
                    if name == 'normal':
                        vectors = pixels.astype(float) / 127.5 - 1
                        self.assertLessEqual(np.max(np.abs(np.linalg.norm(vectors, axis=-1) - 1)), 0.02)
                        self.assertTrue(np.all(pixels[..., 2] > 128))
                    if name in ('height', 'roughness', 'ao'):
                        self.assertGreater(np.ptp(pixels), 0)
                metallic = np.array(Image.open(io.BytesIO(result['maps']['metallic'])))
                self.assertEqual(int(metallic[0, 0]), 255 if kind == 'brushed_metal' else 0)

    def test_normal_direction_matches_wrapped_height(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            maps = proc.generate_texture_set(kind, width=65, height=65, seed=9)['maps']
            height = np.asarray(Image.open(io.BytesIO(maps['height'])), dtype=float)[:-1, :-1] / 255
            normals = np.asarray(Image.open(io.BytesIO(maps['normal'])), dtype=float)[:-1, :-1] / 127.5 - 1
            dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
            dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
            self.assertGreater(np.corrcoef(-dx.ravel(), normals[..., 0].ravel())[0, 1], 0.97)
            self.assertGreater(np.corrcoef(dy.ravel(), normals[..., 1].ravel())[0, 1], 0.97)

    def test_normals_track_both_axes_at_unequal_resolutions(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            samples = []
            for width, height in ((257, 129), (129, 257)):
                payload = proc.generate_texture_set(kind, width=width, height=height, seed=7)['maps']['normal']
                with Image.open(io.BytesIO(payload)) as image:
                    pixels = np.asarray(image, dtype=int)
                samples.append(pixels[::1 if height == 129 else 2, ::1 if width == 129 else 2])
            with self.subTest(kind=kind):
                self.assertLessEqual(np.abs(samples[0] - samples[1]).max(), 2)

    def test_seed_repeatability_and_variation(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            a = proc.generate_texture_set(kind, width=64, height=48, seed=2)
            b = proc.generate_texture_set(kind, width=64, height=48, seed=2)
            c = proc.generate_texture_set(kind, width=64, height=48, seed=3)
            self.assertEqual(a, b)
            for name in ('base_color', 'height', 'normal', 'roughness', 'ao'):
                self.assertNotEqual(a['maps'][name], c['maps'][name], (kind, name))

    def test_variants_share_one_registry(self):
        entries = []
        payloads = {}
        documents = []
        for kind in ('brushed_metal', 'woven_fabric'):
            for seed, width, height in ((2, 64, 48), (3, 64, 48), (2, 65, 48), (2, 64, 49)):
                result = proc.generate_texture_set(kind, seed=seed, width=width, height=height)
                for name, doc in result['documents'].items():
                    entries.append((f'{len(entries)}.json', json.dumps(doc).encode()))
                    path = doc['file']['path']
                    self.assertNotIn(path, payloads.keys())
                    payloads[path] = result['maps'][name]
                    documents.append(doc)

        registry = Registry(entries, payloads=payloads)
        for doc in documents:
            ref = registry.reference(doc['id'], doc['version'])
            self.assertEqual(registry.get(ref), doc)

    def test_large_occlusion_has_contrast_and_seed_variation(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            previous = None
            for seed in (2, 3):
                with self.subTest(kind=kind, seed=seed):
                    payload = proc.generate_texture_set(kind, width=2048, height=2048, seed=seed)['maps']['ao']
                    with Image.open(io.BytesIO(payload)) as image:
                        pixels = np.asarray(image)
                    self.assertGreater(int(pixels.max()) - int(pixels.min()), 5)
                    if previous is not None:
                        self.assertNotEqual(previous, payload)
                    previous = payload

    def test_occlusion_tracks_both_axes_at_unequal_resolutions(self):
        for kind in ('brushed_metal', 'woven_fabric'):
            samples = []
            for width, height in ((257, 129), (129, 257)):
                payload = proc.generate_texture_set(kind, width=width, height=height, seed=7)['maps']['ao']
                with Image.open(io.BytesIO(payload)) as image:
                    pixels = np.asarray(image, dtype=int)
                samples.append(pixels[::1 if height == 129 else 2, ::1 if width == 129 else 2])
            with self.subTest(kind=kind):
                self.assertLessEqual(np.abs(samples[0] - samples[1]).max(), 2)

    def test_invalid_parameters_rejected_before_allocation(self):
        for kwargs in ({'width': 4097}, {'height': 0}, {'width': 4096, 'height': 4096},
                       {'width': True}, {'seed': -1}, {'seed': True}, {'kind': 'wood_grain'}):
            params = {'kind': 'brushed_metal'}
            params.update(kwargs)
            with self.subTest(params=params), mock.patch('numpy.arange', side_effect=AssertionError('allocated')):
                with self.assertRaises(ValueError):
                    proc.generate_texture_set(**params)

    def test_fixture_and_recipe_sampling_stay_distinct(self):
        for kind in proc.KINDS:
            with self.subTest(kind=kind):
                fixture = proc.generate_texture_set(kind, width=96, height=64, seed=5)
                _, maps = small(kind)
                with Image.open(io.BytesIO(fixture['maps']['base_color'])) as image:
                    rgba = np.asarray(image)
                self.assertEqual(rgba.shape, (64, 96, 4))
                np.testing.assert_array_equal(rgba[:, 0], rgba[:, -1])
                rgb = decode(maps['base_color'])
                self.assertEqual(rgb.shape, (64, 96, 3))
                self.assertFalse(np.array_equal(rgb[:, 0], rgb[:, -1]))
                self.assertEqual(maps['base_color'].edge_delta, 0)


if __name__ == '__main__':
    unittest.main()
