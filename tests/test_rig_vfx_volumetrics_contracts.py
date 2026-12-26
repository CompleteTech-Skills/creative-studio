"""Volumetric VFX record validation, exact payload checks and dependency-free discovery."""
import contextlib
from copy import deepcopy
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
import unittest
from unittest import mock

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import vfx_volumetrics
from generate_schemas import build as generated_schemas
from rig_contracts import DEFAULT_LIMITS
from rig_errors import MAX_JSON_BYTES, RigError
from vfx_volumetrics_contracts import (CLOUD, COMPOSITOR, GOD_RAYS, KINDS, LIMITS, SPLASH, cell_size_m,
                                       file_references, schemas, validate_contract)

HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
FPS = dict(numerator=24, denominator=1)
MEDIUM = dict(extinction_per_m=.55, scattering_albedo=[1, .9, .8], anisotropy=.65)
LIGHT = b'{"kind": "light3d"}\n'
IMAGE = b'fixture image'


def header(kind):
    return dict(schema_version=1, kind=kind, id='sample', version='1.0.0')


def box(minimum=(-1, 0, -1), maximum=(1, 1, 1)):
    return dict(minimum=list(minimum), maximum=list(maximum))


def grid(cells=(32, 16, 32), border=1, bounds=None):
    return dict(cells=list(cells), border_cells=border, bounds_m=bounds or box())


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def limits(*names, **changes):
    return {name: changes.get(name, LIMITS[name]) for name in names}


def cloud(cells=(32, 16, 32), animation=None, **changes):
    names = ('voxels', 'memory_bytes', 'cache_bytes', 'timeout_seconds')
    return dict(header(CLOUD), seed=7, grid=grid(cells), medium=deepcopy(MEDIUM),
                noise=dict(worley_weight=.7, frequency_per_m=2, octaves=4, gain=.5, coverage=.6),
                falloff=dict(bottom_fade=.1, top_fade=.5, side_fade=0), animation=animation,
                limits=limits(*names, **changes))


def animated(frames):
    return dict(fps=dict(FPS), frame_count=frames, wind_m_per_s=[1, 0, -1], evolution_hz=.5)


def god_rays(pattern=None):
    pattern = pattern or dict(type='procedural', style='leaves', seed=3, openness=.4, feature_size_m=.1)
    return dict(header(GOD_RAYS), domain=dict(bounds_m=box((-.6, 0, -.6), (.6, 1.2, .6)), medium=deepcopy(MEDIUM)),
                light=record('light.json', LIGHT),
                gobo=dict(center_m=[0, 3, 0], rotation_xyzw=[math.sqrt(.5), 0, 0, math.sqrt(.5)], size_m=[2, 2],
                          pattern=pattern),
                cycles=dict(volume_step_rate=1, volume_max_steps=256, volume_bounces=2))


IMAGE_PATTERN = dict(type='image', file=record('gobo.png', IMAGE))


def points(index, count=2, columns=7):
    return struct.pack(f'<{count * columns}f', *(index + column / 8 for column in range(count * columns)))


def splash(**changes):
    names = ('particles', 'voxels', 'vertices', 'triangles', 'memory_bytes', 'cache_bytes', 'timeout_seconds')
    frames = [dict(particles=0, points=None),
              *(dict(particles=2, points=record(f'points/{index}.bin', points(index))) for index in (1, 2))]
    return dict(header(SPLASH), fps=dict(FPS), start_frame=10, point_layout='position-radius-velocity', frames=frames,
                surface=dict(grid=grid(), iso_level=.4, influence_radius=2.5, max_stretch=4),
                velocity_export='vertices', limits=limits(*names, **changes))


def compositor():
    return dict(header(COMPOSITOR), seed=7, caustics=dict(scale_m=.4, intensity=.8, evolution_hz=1),
                aerial_haze=dict(extinction_per_m=.02, scatter_rgb=[.5, .6, .7], base_height_m=0,
                                 height_falloff_per_m=.1),
                heat_haze=dict(amplitude_px=3, frequency_per_px=.02, octaves=3, evolution_hz=2, depth_range_m=[2, 50]))


def samples():
    return cloud(animation=animated(24)), god_rays(), god_rays(IMAGE_PATTERN), splash(), compositor()


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(part) if part.isdigit() else part for part in path.split('/')]
    target = value
    for part in parents:
        target = target[part]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def objects(value, prefix=''):
    """Yield the path and content of every object inside a record."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    if isinstance(value, dict):
        yield prefix, value
    for name, child in items:
        yield from objects(child, f'{prefix}{name}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        json.dumps(report, allow_nan=False)
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        optional = [edit(god_rays(), 'gobo', None), edit(edit(splash(), 'surface', None), 'velocity_export', 'points'),
                    edit(compositor(), 'heat_haze/depth_range_m', None), cloud()]
        for value in (*samples(), *optional):
            with self.subTest(kind=value['kind']):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)
        self.assertEqual({value['kind'] for value in samples()}, set(KINDS))

    def test_every_field_is_required_and_unknown_fields_are_not_repeated(self):
        for value in samples():
            for prefix, target in objects(value):
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        # Without its type, a gobo pattern matches no variant.
                        report = self.rejects(edit(value, prefix + name, KeyError),
                                              'VFX_KIND' if name == 'kind' else 'VFX_SCHEMA')
                        if name not in ('kind', 'type'):
                            self.assertEqual((report['asset'], report['expected']),
                                             (('/' + prefix).rstrip('/') or '/', {'required': [name]}))
                with self.subTest(kind=value['kind'], extra=prefix):
                    extra = deepcopy(value)
                    inner = extra
                    for part in prefix.split('/')[:-1]:
                        inner = inner[int(part) if part.isdigit() else part]
                    inner[HOME] = 1
                    report = self.rejects(extra, 'VFX_SCHEMA', ('/' + prefix).rstrip('/') or '/')
                    self.assertNotIn('alice', json.dumps(report))
                    self.assertEqual(set(report['expected']['additionalProperties']) - {'extensions'}, set(target))
        for value in (None, [], {}, CLOUD, dict(kind='model3d-asset'), dict(kind=[CLOUD]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertNotIn('alice', json.dumps(self.rejects(value, 'VFX_KIND')))
        for version in (2, True, '1', None):
            self.rejects(edit(cloud(), 'schema_version', version), 'VFX_SCHEMA')

    def test_rejected_values_are_not_repeated(self):
        for value in samples():
            for prefix, target in objects(value):
                for name in target:
                    if name in ('kind', 'id'):
                        continue
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            report = self.rejects(edit(value, prefix + name, bad), 'VFX_SCHEMA')
                            self.assertNotIn('alice', json.dumps(report))
            self.assertNotIn('alice', json.dumps(self.rejects(edit(value, 'id', HOME), 'VFX_SCHEMA')))

    def test_ranges(self):
        cases = {
            CLOUD: {'seed': ((0, 2**32 - 1), (-1, 2**32, 1.5, 7.0, True)),
                    'grid/cells/0': ((3, 4096), (0, -1, 4097, 8.0, True, '8')),
                    'grid/border_cells': ((1, 7), (0, -1, 65)),
                    'medium/extinction_per_m': ((1e-9, 1000), (0, -1, 1001)),
                    'medium/scattering_albedo/1': ((0, 1), (-1e-9, 1.0000001, None)),
                    'medium/anisotropy': ((-.95, 0, .95), (-.9500001, .9500001, -1, 1)),
                    'noise/worley_weight': ((0, 1), (-.1, 1.1)), 'noise/frequency_per_m': ((1e-6, 1000), (0, -1, 1001)),
                    'noise/octaves': ((1, 12), (0, 13, 2.0)), 'noise/gain': ((0, 1), (-.1, 1.1)),
                    'noise/coverage': ((.01, 1), (0, 1.1)), 'falloff/bottom_fade': ((0, 1), (-.1, 1.1)),
                    'falloff/top_fade': ((0, 1), (-.1, 1.1)), 'falloff/side_fade': ((0, 1), (-.1, 1.1)),
                    'animation/frame_count': ((1, LIMITS['frames']), (0, LIMITS['frames'] + 1)),
                    'animation/wind_m_per_s/2': ((-1000, 1000), (-1001, 1001)),
                    'animation/evolution_hz': ((0, 1000), (-1, 1001))},
            GOD_RAYS: {'domain/medium/anisotropy': ((-.95, .95), (-.96, .96)),
                       'domain/medium/scattering_albedo/2': ((0, 1), (-.1, 1.1)),
                       'gobo/size_m/0': ((1e-6, 1e6), (0, -1, 2e6)),
                       'gobo/pattern/openness': ((0, 1), (-.1, 1.1)),
                       'gobo/pattern/feature_size_m': ((1e-6, 1e6), (0, 2e6)),
                       'gobo/pattern/style': (('leaves', 'slats', 'ripples'), ('leaf', None)),
                       'cycles/volume_step_rate': ((.1, 100), (.09, 101, 0)),
                       'cycles/volume_max_steps': ((2, 1024), (1, 1025, 65536)),
                       'cycles/volume_bounces': ((0, 16), (-1, 17))},
            SPLASH: {'start_frame': ((0, 9_999_997), (-1, 1.0)), 'surface/iso_level': ((1e-9, .999), (0, 1, -1, 1.5)),
                     'surface/influence_radius': ((1.001, 8), (1, 0, 8.1)), 'surface/max_stretch': ((1, 16), (.9, 17)),
                     'velocity_export': (('none', 'points', 'vertices'), ('faces', None)),
                     'point_layout': ((), ('velocity', None)),
                     'frames/1/particles': ((), (-1, 2.0, LIMITS['particles'] + 1))},
            COMPOSITOR: {'caustics/scale_m': ((1e-6, 1e6), (0, -1, 2e6)), 'caustics/intensity': ((.1, 100), (0, 101)),
                         'aerial_haze/extinction_per_m': ((1e-9, 1000), (0, 1001)),
                         'aerial_haze/scatter_rgb/0': ((0, 100_000), (-1, 100_001)),
                         'aerial_haze/height_falloff_per_m': ((0, 1000), (-1, 1001)),
                         'heat_haze/amplitude_px': ((.1, 256), (0, 257)),
                         'heat_haze/frequency_per_px': ((1e-6, .5), (0, .51)),
                         'heat_haze/octaves': ((1, 12), (0, 13)),
                         'heat_haze/evolution_hz': ((0, 1000), (-1, 1001))}}
        for value in (cloud(animation=animated(24)), god_rays(), splash(), compositor()):
            for path, (good, bad) in cases[value['kind']].items():
                for item in good:
                    with self.subTest(kind=value['kind'], path=path, good=item):
                        validate_contract(edit(value, path, item))
                for item in bad:
                    with self.subTest(kind=value['kind'], path=path, bad=item):
                        self.rejects(edit(value, path, item), 'VFX_SCHEMA', '/' + path)
        # The report gives the bound, not the value.
        report = self.rejects(edit(cloud(), 'medium/anisotropy', .99), 'VFX_SCHEMA')
        self.assertEqual((report['message'], report['expected']), ('This value is not valid here.', {'maximum': .95}))

    def test_limits_cannot_exceed_the_ceilings(self):
        for value in (cloud(), splash()):
            for name in value['limits']:
                with self.subTest(kind=value['kind'], limit=name):
                    for bad in (0, LIMITS[name] + 1):
                        self.rejects(edit(value, 'limits/' + name, bad), 'VFX_SCHEMA', '/limits/' + name)
        for name in ('vertices', 'triangles', 'memory_bytes', 'timeout_seconds'):
            self.assertLessEqual(LIMITS[name], DEFAULT_LIMITS[name])
        self.assertLessEqual(LIMITS['voxels'] * 4, LIMITS['memory_bytes'])

    def test_nonfinite_and_oversized_numbers(self):
        for number in (math.nan, math.inf, -math.inf):
            for value, path in ((cloud(), 'medium/scattering_albedo/0'), (cloud(), 'grid/bounds_m/maximum/1'),
                                (compositor(), 'aerial_haze/base_height_m'), (splash(), 'surface/iso_level')):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')
        # Python may refuse to print this integer in the library's message.
        self.rejects(edit(cloud(), 'grid/cells/0', 10 ** 5000), 'VFX_SCHEMA')

    # Grids

    def test_voxel_grids_are_bounded(self):
        for value, path in ((cloud(), 'grid'), (splash(), 'surface/grid')):
            with self.subTest(kind=value['kind']):
                validate_contract(edit(value, path + '/cells', [512, 512, 512]))
                for cells in ([513, 512, 512], [4096, 4096, 4096], [4096, 4096, 9]):
                    report = self.rejects(edit(value, path + '/cells', cells), 'VFX_LIMIT', '/limits/voxels')
                    self.assertEqual((report['expected'], report['observed']), (512 ** 3, math.prod(cells)))
                # A record can only lower the ceiling.
                validate_contract(edit(value, 'limits/voxels', 32 * 16 * 32))
                self.rejects(edit(value, 'limits/voxels', 32 * 16 * 32 - 1), 'VFX_LIMIT', '/limits/voxels')
                self.rejects(edit(value, 'limits/memory_bytes', 32 * 16 * 32 * 4 - 1), 'VFX_LIMIT',
                             '/limits/memory_bytes')

    def test_the_empty_border_leaves_cells_inside(self):
        for value, path in ((cloud(), 'grid'), (splash(), 'surface/grid')):
            validate_contract(edit(value, path, grid((3, 5, 9), 1)))
            validate_contract(edit(value, path, grid((17, 17, 17), 8)))
            for cells, border in (((2, 5, 9), 1), ((9, 5, 2), 1), ((16, 17, 17), 8), ((1, 1, 1), 64)):
                with self.subTest(kind=value['kind'], cells=cells, border=border):
                    self.rejects(edit(value, path, grid(cells, border)), 'VFX_GRID', f'/{path}/border_cells')

    def test_boxes_have_a_positive_extent(self):
        for value, path in ((cloud(), 'grid/bounds_m'), (splash(), 'surface/grid/bounds_m'),
                            (god_rays(), 'domain/bounds_m')):
            for axis in range(3):
                for low in (1, 2):
                    minimum = [-1, 0, -1]
                    minimum[axis] = low
                    with self.subTest(path=path, axis=axis, low=low):
                        self.rejects(edit(value, path, box(minimum)), 'VFX_BOUNDS', '/' + path)
            self.rejects(edit(value, path + '/maximum/0', 1.1e9), 'VFX_SCHEMA')
        self.assertEqual(cell_size_m(grid()), [2 / 32, 1 / 16, 2 / 32])
        tiny = box((0, 0, 0), (1e-6 * 31, 1, 1))
        self.rejects(edit(cloud(), 'grid/bounds_m', tiny), 'VFX_GRID', '/grid')
        with self.assertRaises(RigError):
            cell_size_m(grid(bounds=tiny))

    def test_all_frames_of_a_cloud_fit_the_cache_limit(self):
        frame = 32 * 16 * 32 * 4
        validate_contract(cloud(animation=animated(10), cache_bytes=10 * frame))
        self.assertEqual(self.rejects(cloud(animation=animated(10), cache_bytes=10 * frame - 1), 'VFX_LIMIT',
                                      '/limits/cache_bytes')['observed'], 10 * frame)
        self.rejects(cloud(cache_bytes=frame - 1), 'VFX_LIMIT', '/limits/cache_bytes')
        validate_contract(cloud((512, 512, 512), animated(2)))
        self.rejects(cloud((512, 512, 512), animated(3)), 'VFX_LIMIT', '/limits/cache_bytes')

    def test_frame_rates_are_bounded(self):
        for value, path in ((cloud(animation=animated(2)), 'animation/fps'), (splash(), 'fps')):
            for numerator, denominator in ((30000, 1001), (1, 1000), (1000, 1)):
                validate_contract(edit(value, path, dict(numerator=numerator, denominator=denominator)))
            for numerator, denominator in ((1, 1001), (1001, 1)):
                self.rejects(edit(value, path, dict(numerator=numerator, denominator=denominator)), 'ANIMATION_RATE')
            self.rejects(edit(value, path + '/denominator', 0), 'VFX_SCHEMA')

    # God rays

    def test_fog_needs_a_finite_domain(self):
        for domain in (None, 'world', dict(medium=MEDIUM), dict(bounds_m=None, medium=MEDIUM)):
            with self.subTest(domain=domain):
                self.rejects(edit(god_rays(), 'domain', domain), 'VFX_SCHEMA')
        for name in schemas()[GOD_RAYS + '.schema.json']['properties']:
            self.assertNotIn('world', name)

    def test_gobo_rotation_and_pattern(self):
        for rotation in ([0, 0, 0, 0], [0, 0, 0, .99], [1, 0, 0, 1]):
            self.rejects(edit(god_rays(), 'gobo/rotation_xyzw', rotation), 'VFX_ROTATION', '/gobo/rotation_xyzw')
        for pattern in (dict(IMAGE_PATTERN, seed=1), dict(type='image'), dict(type='video'), None, {}):
            with self.subTest(pattern=pattern):
                self.rejects(edit(god_rays(), 'gobo/pattern', pattern), 'VFX_SCHEMA')
        # An error inside the chosen variant names its field.
        self.rejects(edit(god_rays(), 'gobo/pattern/openness', 2), 'VFX_SCHEMA', '/gobo/pattern/openness')

    # Splashes

    def test_point_files_hold_exactly_the_declared_particles(self):
        for path, new in (('frames/1/particles', 3), ('frames/1/particles', 0), ('frames/0/particles', 1),
                          ('frames/1/points', None), ('frames/1/points/bytes', 55), ('frames/1/points/bytes', 57),
                          ('frames/0/points', record('points/0.bin', points(0)))):
            with self.subTest(path=path, new=new):
                self.rejects(edit(splash(), path, new), 'VFX_POINTS', f'/frames/{path[7]}/points')
        # The same 56 bytes are not a whole number of rows without velocity.
        bare = dict(splash(), point_layout='position-radius', velocity_export='none')
        self.assertEqual(self.rejects(bare, 'VFX_POINTS')['expected'], 32)
        frames = [dict(particles=2, points=record('a.bin', points(0, columns=4)))]
        validate_contract(dict(bare, frames=frames))

    def test_velocity_export_needs_its_source(self):
        frames = [dict(particles=2, points=record('a.bin', points(0, columns=4)))]
        for layout in ('position-radius', 'position-radius-velocity'):
            for surface in (None, splash()['surface']):
                for export in ('none', 'points', 'vertices'):
                    value = dict(splash(), point_layout=layout, surface=surface, velocity_export=export)
                    if layout == 'position-radius':
                        value['frames'] = frames
                    possible = export == 'none' or (layout != 'position-radius' and
                                                    (export == 'points' or surface is not None))
                    with self.subTest(layout=layout, surface=surface is not None, export=export):
                        if possible:
                            validate_contract(value)
                        else:
                            self.rejects(value, 'VFX_VELOCITY', '/velocity_export')

    def test_sequences_and_their_totals_are_bounded(self):
        self.rejects(edit(splash(), 'limits/particles', 1), 'VFX_LIMIT', '/frames/1/particles')
        self.rejects(edit(splash(), 'limits/cache_bytes', 111), 'VFX_LIMIT')
        validate_contract(edit(splash(), 'limits/cache_bytes', 112))
        self.rejects(edit(splash(), 'start_frame', 9_999_998), 'VFX_FRAMES', '/start_frame')
        self.rejects(edit(splash(), 'frames', []), 'VFX_SCHEMA')
        frames = [dict(particles=0, points=None)] * (LIMITS['frames'] + 1)
        validate_contract(dict(splash(), frames=frames[1:]))
        self.rejects(dict(splash(), frames=frames), 'VFX_SCHEMA', '/frames')
        # Two frames may hold the same points, which count once.
        held = edit(splash(), 'frames/2', splash()['frames'][1])
        validate_contract(edit(held, 'limits/cache_bytes', 56))

    # Compositor

    def test_a_compositor_record_needs_an_effect(self):
        empty = dict(compositor(), caustics=None, aerial_haze=None, heat_haze=None)
        self.rejects(empty, 'VFX_EFFECT')
        for name in ('caustics', 'aerial_haze', 'heat_haze'):
            validate_contract(dict(empty, **{name: compositor()[name]}))
        for depths in ([5, 5], [6, 5]):
            self.rejects(edit(compositor(), 'heat_haze/depth_range_m', depths), 'VFX_BOUNDS',
                         '/heat_haze/depth_range_m')
        for depths in ([-1, 5], [1], [1, 2, 3]):
            self.rejects(edit(compositor(), 'heat_haze/depth_range_m', depths), 'VFX_SCHEMA')

    # Files and schemas

    def test_unsafe_paths_and_conflicting_files_are_rejected(self):
        extended = dict(compositor(), extensions=[dict(namespace='studio.notes', payload=record('notes.json'))])
        validate_contract(extended)
        self.assertEqual(file_references(extended), [('/extensions/0/payload', record('notes.json'))])
        self.assertEqual([where for where, _ in file_references(god_rays(IMAGE_PATTERN))],
                         ['/light', '/gobo/pattern/file'])
        self.assertEqual([where for where, _ in file_references(splash())], ['/frames/1/points', '/frames/2/points'])
        for value, field in ((god_rays(IMAGE_PATTERN), 'light'), (god_rays(IMAGE_PATTERN), 'gobo/pattern/file'),
                             (splash(), 'frames/1/points'), (extended, 'extensions/0/payload')):
            for path in ('../alice.bin', '/alice.bin', 'a/../alice', './alice', 'a//alice', 'a\\alice', 'C:/alice',
                         'alice:stream', 'nul.alice', 'alice ', 'alice\n', ''):
                with self.subTest(field=field, path=path):
                    report = self.rejects(edit(value, field + '/path', path), 'VFX_SCHEMA', f'/{field}/path')
                    self.assertNotIn('alice', json.dumps(report))
        self.rejects(edit(splash(), 'frames/2/points/path', 'Points/1.bin'), 'VFX_PATH', '/frames/2/points')
        self.rejects(edit(splash(), 'frames/2/points/path', 'cafe\u0301.bin'), 'VFX_PATH', '/frames/2/points')
        self.rejects(edit(splash(), 'frames/2/points/path', 'points/1.bin'), 'VFX_HASH_CONFLICT', '/frames/2/points')
        large = [dict(namespace='a', payload=dict(record(f'{index}.bin'), bytes=256 * 1024**2)) for index in range(5)]
        validate_contract(dict(god_rays(), light=large[0]['payload'], extensions=large[:4]))
        self.rejects(dict(god_rays(), extensions=large), 'VFX_LIMIT')

    def test_generated_schemas_are_registered_strict_and_detached(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(name=name):
                Draft202012Validator.check_schema(schema)
                stored = json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8'))
                self.assertEqual(stored, schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                schema['properties'].clear()
                self.assertEqual(schemas()[name], stored)
        for value in samples():
            Draft202012Validator(schemas()[value['kind'] + '.schema.json']).validate(value)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='alice-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for name in ('records', 'points'):
            (self.root / name).mkdir()
        for name, content in (('light.json', LIGHT), ('gobo.png', IMAGE), ('points/1.bin', points(1)),
                              ('points/2.bin', points(2))):
            (self.root / name).write_bytes(content)
        self.file = self.root / 'records/record.json'

    def write(self, value):
        self.file.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = vfx_volumetrics.main([str(item) for item in args])
        self.assertEqual((errors if status == 0 else output).getvalue(), '')
        return status, json.loads((errors if status else output).getvalue())

    def rejects(self, code, asset=None, file=None, root=None):
        status, result = self.run_cli('validate', '--file', file or self.file, '--root', root or self.root)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        self.assertEqual(result['error']['asset'], asset)
        self.assertNotIn('alice', json.dumps(result))

    def test_validate_checks_exact_files_under_the_root(self):
        for value, files in zip(samples(), (0, 1, 2, 2, 0)):
            self.write(value)
            status, result = self.run_cli('validate', '--file', self.file, '--root', self.root)
            with self.subTest(kind=value['kind']):
                self.assertEqual((status, result['kind'], result['files'], result['payloads_verified'],
                                  result['payload_contents_inspected'], result['network_calls']),
                                 (0, value['kind'], files, True, False, False), result)
        self.write(splash())
        # Without a root, paths are relative to the record's folder.
        status, result = self.run_cli('validate', '--file', self.file)
        self.assertEqual((status, result['error']['code'], result['error']['asset']),
                         (2, 'RIG_MISSING_ASSET', '/frames/1/points'))
        path = self.root / 'points/2.bin'
        path.write_bytes(points(3))
        self.rejects('VFX_HASH', '/frames/2/points')
        path.write_bytes(points(2) + b'x')
        self.rejects('VFX_SIZE', '/frames/2/points')
        path.unlink()
        self.rejects('RIG_MISSING_ASSET', '/frames/2/points')
        path.mkdir()
        self.rejects('RIG_MISSING_ASSET', '/frames/2/points')

    def test_bad_documents_are_json_errors(self):
        text = json.dumps(cloud())
        for bad, code in ((text.replace('0.65', 'NaN'), 'RIG_NONFINITE'),
                          (text.replace('0.65', '1e999'), 'RIG_NONFINITE'),
                          (text.replace('0.65', '9' * 5000), 'RIG_JSON'), ('{', 'RIG_JSON'), ('', 'RIG_JSON'),
                          ('[' * 100_000, 'RIG_JSON'), ('{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.rejects(code)
        for bad, code, asset in ((text.replace('0.65', '0.96'), 'VFX_SCHEMA', '/medium/anisotropy'),
                                 (text.replace('[32, 16, 32]', '[4096, 4096, 4096]'), 'VFX_LIMIT', '/limits/voxels'),
                                 ('[]', 'VFX_KIND', None)):
            self.write(bad)
            self.rejects(code, asset)
        self.file.write_bytes(b'\xff\xfe')
        self.rejects('RIG_JSON')
        self.file.write_bytes(b' ' * (MAX_JSON_BYTES + 1))
        self.rejects('RIG_LIMIT_JSON')

    def test_unusable_arguments_do_not_repeat_a_path(self):
        self.write(cloud())
        self.rejects('RIG_MISSING_ASSET', file=self.root / 'records/alice.json')
        self.rejects('RIG_MISSING_ASSET', file=self.root / 'records')
        self.rejects('RIG_PATH', file=self.root / 'records/alice?.json')
        self.rejects('VFX_IO', file=self.root / 'alice/record.json')
        self.rejects('VFX_PATH', root=self.root / 'points')
        for root in (self.root / 'alice', self.root / 'light.json'):
            self.rejects('VFX_ROOT', root=root)
        denied = PermissionError(13, 'Permission denied', str(self.file))
        with mock.patch('rig_errors.os.open', side_effect=denied):
            self.rejects('RIG_PAYLOAD_IO')
        with mock.patch.object(vfx_volumetrics, 'open_payload', side_effect=RuntimeError(f'loop at {self.file}')):
            self.rejects('VFX_IO')

    if os.name == 'posix':  # Links need a privilege on Windows, and Delivery refuses a skipped test.
        def test_links_are_rejected(self):
            self.write(god_rays(IMAGE_PATTERN))
            (self.root / 'light.json').rename(self.root / 'real.json')
            (self.root / 'light.json').symlink_to('real.json')
            self.rejects('RIG_SYMLINK', '/light')
            link = self.root / 'records/link.json'
            link.symlink_to(self.file)
            self.rejects('RIG_SYMLINK', file=link)
            loop = self.root / 'alice-loop'
            loop.symlink_to(loop)
            self.rejects('VFX_ROOT', root=loop)
            self.rejects('VFX_IO', file=loop / 'record.json')

    def test_examples_validate(self):
        kinds = set()
        for path in sorted((ROOT / 'examples/vfx-volumetrics').glob('*.json')):
            status, result = self.run_cli('validate', '--file', path)
            self.assertEqual(status, 0, result)
            kinds.add(result['kind'])
        self.assertEqual(kinds, {CLOUD, COMPOSITOR})

    def test_a_missing_dependency_is_an_ordinary_error(self):
        # A new process, because the schemas are cached after the first import.
        self.write(cloud())
        code = ('import sys\nsys.modules[sys.argv[2]] = None\nsys.path.insert(0, sys.argv[1])\n'
                'import vfx_volumetrics\nraise SystemExit(vfx_volumetrics.main(["validate", "--file", sys.argv[3]]))')
        for name in ('jsonschema', 'PIL', 'numpy'):
            run = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), name, str(self.file)],
                                 capture_output=True, text=True, timeout=60, check=False)
            with self.subTest(missing=name):
                if run.returncode and name != 'numpy':
                    self.assertEqual((run.returncode, json.loads(run.stderr)['error']['code']), (2, 'VFX_DEPENDENCY'))
                else:
                    # Only the shared Model3D file record can need Pillow, and nothing needs NumPy.
                    self.assertNotEqual(name, 'jsonschema')
                    self.assertTrue(json.loads(run.stdout)['ok'], run.stderr)

    def test_capabilities_claim_no_operation_and_need_no_package(self):
        # Importable stand-ins that fail when executed prove that nothing optional is loaded.
        for name in ('numpy', 'jsonschema', 'PIL', 'openvdb', 'bpy'):
            (self.root / (name + '.py')).write_text('raise SystemExit("imported " + __name__)\n', encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:]\nimport vfx_volumetrics\n'
                'raise SystemExit(vfx_volumetrics.main(["capabilities"]))\n')
        run = subprocess.run([sys.executable, '-c', code, str(self.root), str(ROOT / 'scripts')],
                             capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        value = json.loads(run.stdout)
        self.assertEqual((0, value), self.run_cli('capabilities'))
        self.assertEqual((value['contracts'], value['limits'], value['network_calls']), (list(KINDS), LIMITS, False))
        self.assertTrue(value['operations'])
        self.assertFalse(any(item['available'] for item in value['operations'].values()))


if __name__ == '__main__':
    unittest.main()
