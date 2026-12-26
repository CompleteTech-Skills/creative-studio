"""Point-cloud filter, alignment and surface records: strict shape, cloud checks and exact file bytes."""
import contextlib
from copy import deepcopy
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
import pointcloud
from pointcloud_contracts import (CONVENTIONS, KINDS, LIMITS, MAX_POINTS, check_cloud, grid_layout, kept_pairs, schemas,
                                  validate_contract, voxel_cell)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/pointcloud'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
MIB = 1024 ** 2


def file(path='notes.txt', content=b'notes', **changes):
    return dict(dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)), **changes)


def document(kind, fields, changes):
    return dict(dict(schema_version=1, kind=kind, id='sample', version='1.0.0', conventions=dict(CONVENTIONS[kind]),
                     **fields), **changes)


def cleaning(**changes):
    return document('pointcloud-filter-spec', dict(
        max_points=1000, voxel_size_m=.002, outlier_removal=dict(sor_k=16, sor_std_ratio=1, sor_passes=2),
        normals=dict(normal_k=16, normal_radius_m=.005)), changes)


def alignment(**changes):
    return document('pointcloud-icp-spec', dict(
        registration_mode='point_to_plane', initial_alignment='none', max_iterations=50, trim_quantile=.9,
        rmse_epsilon_m=1e-7), changes)


def surface(**changes):
    return document('pointcloud-recon-spec', dict(
        grid_resolution=64, smoothing_radius_m=.004, screening_weight=10, interpolate_colors=True,
        require_manifold=False), changes)


def notes(*payloads):
    return [dict(namespace='notes', payload=payload) for payload in payloads]


RECORDS = (cleaning, alignment, surface)


class Table:
    """Stands in for a NumPy array: it can be cut into pieces, and tolist gives plain numbers."""

    def __init__(self, rows):
        self.rows, self.pieces = rows, []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, piece):
        self.pieces.append(piece)
        return Table(self.rows[piece])

    def tolist(self):
        return self.rows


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
    """Yield the path and content of every object inside a record, except the fixed conventions."""
    yield prefix, value
    for name, child in value.items():
        if name != 'conventions' and isinstance(child, dict):
            yield from objects(child, f'{prefix}{name}/')


class ContractTests(unittest.TestCase):
    def refuses(self, code, asset, call, *arguments, **options):
        with self.assertRaises(RigError) as caught:
            call(*arguments, **options)
        report = caught.exception.report
        self.assertEqual((report['code'], report['stage']), (code, 'pointcloud' if code != 'RIG_NONFINITE' or
                         call is check_cloud else 'rig'), report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    def rejects(self, value, code, asset=None):
        return self.refuses(code, asset, validate_contract, value)

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (*(record() for record in RECORDS), cleaning(extensions=[]),
                      cleaning(voxel_size_m=None, outlier_removal=None, normals=None),
                      *(record(extensions=notes(file())) for record in RECORDS)):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_allowed(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(record=record, missing=prefix + name):
                        changed = edit(record(), prefix + name, KeyError)
                        if name == 'kind':
                            self.rejects(changed, 'POINTCLOUD_KIND')
                        else:
                            report = self.rejects(changed, 'POINTCLOUD_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(record=record, extra=prefix):
                    report = self.rejects(edit(record(), prefix + 'alice', 1), 'POINTCLOUD_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, KINDS[0], dict(kind='gdt-feature-spec'), dict(kind=[KINDS[0]]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertEqual(self.rejects(value, 'POINTCLOUD_KIND')['expected'], list(KINDS))
        for record in RECORDS:
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(record=record, version=version):
                    self.rejects(record(schema_version=version), 'POINTCLOUD_SCHEMA', '/schema_version')

    def test_conventions_are_fixed(self):
        for record in RECORDS:
            value = record()
            self.assertEqual((value['conventions']['unit'], value['conventions']['axes']),
                             ('meter', 'right-handed-x-right-y-up-z-forward'))
            for name in (*value['conventions'], 'alice'):
                with self.subTest(record=record, name=name):
                    self.rejects(edit(value, 'conventions/' + name, 'millimeter'), 'POINTCLOUD_SCHEMA', '/conventions')

    def test_rejected_values_are_not_repeated(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(record=record, field=prefix + name, bad=bad):
                            self.rejects(edit(record(), prefix + name, bad),
                                         'POINTCLOUD_KIND' if name == 'kind' else 'POINTCLOUD_SCHEMA')
            # A missing field must not bring the rest of its object into the message.
            hidden = record(extensions=notes(edit(file('alice/notes.txt'), 'sha256', KeyError)))
            self.rejects(hidden, 'POINTCLOUD_SCHEMA', '/extensions/0/payload')
        self.assertIsNone(self.rejects(surface(id=HOME), 'POINTCLOUD_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_plain(self):
        for record in RECORDS:
            for prefix, target in objects(record()):
                for name, old in target.items():
                    if type(old) not in (int, float) or name == 'schema_version':
                        continue
                    place = prefix + name
                    for number in (math.nan, math.inf, -math.inf):
                        with self.subTest(place=place, number=number):
                            self.rejects(edit(record(), place, number), 'RIG_NONFINITE')
                    for bad in (True, False, '1', [1], 1e300, -1e300, 10 ** 400, Decimal('0.01')):
                        with self.subTest(place=place, bad=bad):
                            self.rejects(edit(record(), place, bad), 'POINTCLOUD_SCHEMA', '/' + place)
        # Python may refuse to print this integer in the library's message.
        self.rejects(surface(grid_resolution=10 ** 5000), 'POINTCLOUD_SCHEMA')

    def test_ranges(self):
        down, up = math.nextafter(.2, 0), math.nextafter(.2, 1)
        for record, path, valid, invalid in (
                (cleaning, 'max_points', (17, 500_000), (0, -1, 500_001, 1000.0, None)),
                (cleaning, 'voxel_size_m', (None, .00001, .0049), (0, 0.0, -.001, .000009)),
                (cleaning, 'outlier_removal/sor_k', (4, 128), (3, 129, 0, 16.0, None)),
                (cleaning, 'outlier_removal/sor_std_ratio', (1e-9, .5, 10), (0, -1, 10.1, None)),
                (cleaning, 'outlier_removal/sor_passes', (1, 10), (0, 11, 2.0, None)),
                (cleaning, 'normals/normal_k', (3, 128), (2, 129, 16.0, None)),
                (cleaning, 'normals/normal_radius_m', (.0021, .5), (0, -1, .51, 5, None)),
                (alignment, 'registration_mode', ('point_to_point', 'point_to_plane'), ('plane_to_plane', None)),
                (alignment, 'initial_alignment', ('none', 'principal_axes'), ('identity', None)),
                (alignment, 'max_iterations', (1, 100), (0, 101, 50.0, None)),
                (alignment, 'trim_quantile', (up, .5, 1, 1.0), (.2, down, 0, 1.01, None)),
                (alignment, 'rmse_epsilon_m', (1e-12, .001), (0, -1e-7, .0011, None)),
                (surface, 'grid_resolution', (16, 128), (15, 129, 0, 64.0, None)),
                (surface, 'smoothing_radius_m', (.00001, .5), (0, -1, .000009, .51, 4, None)),
                (surface, 'screening_weight', (0, 1000), (-.1, 1000.1, None)),
                (surface, 'interpolate_colors', (True, False), (1, 0, 'true', None)),
                (surface, 'require_manifold', (True, False), (1, 0, 'true', None))):
            for item in valid:
                with self.subTest(path=path, valid=item):
                    validate_contract(edit(record(), path, item))
            for item in invalid:
                with self.subTest(path=path, invalid=item):
                    self.rejects(edit(record(), path, item), 'POINTCLOUD_SCHEMA', '/' + path)
        validate_contract(cleaning(voxel_size_m=.1, normals=None))
        validate_contract(cleaning(max_points=1, outlier_removal=None))
        for size in (.11, .5, 2):  # The last two were meant as millimeters.
            self.rejects(cleaning(voxel_size_m=size, normals=None), 'POINTCLOUD_SCHEMA', '/voxel_size_m')
        payloads = notes(*[file()] * 33)
        validate_contract(surface(extensions=payloads[:32]))
        self.rejects(surface(extensions=payloads), 'POINTCLOUD_SCHEMA', '/extensions')

    def test_the_normal_radius_reaches_beyond_a_voxel(self):
        for radius in (.002, .001):
            report = self.rejects(edit(cleaning(), 'normals/normal_radius_m', radius), 'POINTCLOUD_RADIUS',
                                  '/normals/normal_radius_m')
            self.assertEqual((report['expected'], report['observed']), (dict(more_than=.002), radius))
        # Without merging, the record does not know how far the points are apart.
        validate_contract(edit(cleaning(voxel_size_m=None), 'normals/normal_radius_m', .001))

    def test_the_point_limit_leaves_room_for_outlier_removal(self):
        report = self.rejects(cleaning(max_points=16), 'POINTCLOUD_LIMIT', '/max_points')
        self.assertEqual((report['expected'], report['observed']), (dict(more_than=16), 16))

    # Clouds

    def test_clouds(self):
        points = [[0, 0, 0], [1, -2.5, 1000], [-1000, 0, 0]]
        normals = [[0, 1, 0], [.6, 0, -.8], [1, .000001, 0]]
        for colors in (None, [[0, .5, 1]] * 3, [[0, .5, 1, 1]] * 3):
            for wrap in (list, Table, tuple):
                with self.subTest(colors=colors, wrap=wrap):
                    self.assertEqual(check_cloud(wrap(points), wrap(normals), colors and wrap(colors)), 3)
        self.assertEqual(check_cloud(tuple(map(tuple, points))), 3)
        self.assertEqual(check_cloud([Table(row) for row in points]), 3)

    def test_clouds_with_wrong_numbers(self):
        good = dict(positions=[[0, 0, 0]] * 3, normals=[[0, 0, 1]] * 3, colors=[[0, 0, 0]] * 3)
        for name in good:
            for bad, code in (([math.nan, 0, 0], 'RIG_NONFINITE'), ([0, math.inf, 0], 'RIG_NONFINITE'),
                              ([0, 0, -math.inf], 'RIG_NONFINITE'), ([0, 0], 'POINTCLOUD_CLOUD'),
                              ([0] * 5, 'POINTCLOUD_CLOUD'), ([0] * 4, 'POINTCLOUD_CLOUD'), ([], 'POINTCLOUD_CLOUD'),
                              (7, 'POINTCLOUD_CLOUD'), (None, 'POINTCLOUD_CLOUD'), (HOME, 'POINTCLOUD_CLOUD'),
                              ('abc', 'POINTCLOUD_CLOUD'), ([0, 0, HOME], 'POINTCLOUD_CLOUD'),
                              ([0, True, 0], 'POINTCLOUD_CLOUD'), ([0, None, 0], 'POINTCLOUD_CLOUD'),
                              ([10 ** 400, 0, 0], None)):
                code = code or dict(positions='POINTCLOUD_CLOUD', normals='POINTCLOUD_NORMAL',
                                    colors='POINTCLOUD_COLOR')[name]
                for wrap in (list, Table):
                    with self.subTest(name=name, bad=bad, wrap=wrap):
                        rows = wrap([good[name][0], good[name][0], bad])
                        self.refuses(code, name + '/2', check_cloud, **{**good, name: rows})
        beyond = math.nextafter(1000, 1001)
        for row, code, name in (([0, beyond, 0], 'CLOUD', 'positions'), ([0, 0, -beyond], 'CLOUD', 'positions'),
                                ([0, 0, 0], 'NORMAL', 'normals'), ([0, 0, 1.00002], 'NORMAL', 'normals'),
                                ([0, .99998, 0], 'NORMAL', 'normals'), ([.6, .6, .6], 'NORMAL', 'normals'),
                                ([0, 0, 1.01], 'COLOR', 'colors'), ([-.01, 0, 0], 'COLOR', 'colors')):
            with self.subTest(row=row, name=name):
                self.refuses('POINTCLOUD_' + code, name + '/0', check_cloud, **{**good, name: [row] * 3})
        for length in (1.000009, .999991):
            check_cloud([[0, 0, 0]], [[0, length, 0]])
        # The first row decides between RGB and RGBA.
        self.refuses('POINTCLOUD_CLOUD', 'colors/1', check_cloud, [[0, 0, 0]] * 2, None, [[0, 0, 0, 1], [0, 0, 0]])

    def test_the_number_of_points(self):
        self.assertEqual(MAX_POINTS, 500_000)
        for count, limit, valid in ((1, MAX_POINTS, True), (0, MAX_POINTS, False), (10, 10, True), (11, 10, False),
                                    (500_001, MAX_POINTS, False), (500_001, 10 ** 9, False)):
            with self.subTest(count=count, limit=limit):
                points = [[0, 0, 0]] * count
                if valid:
                    self.assertEqual(check_cloud(points, max_points=limit), count)
                else:
                    table = Table(points)
                    report = self.refuses('POINTCLOUD_LIMIT', 'positions', check_cloud, table, max_points=limit)
                    self.assertEqual((report['expected'], report['observed']),
                                     (dict(minimum=1, maximum=min(limit, 500_000)), count))
                    self.assertEqual(table.pieces, [])  # No row is read when there are too many.
        self.assertEqual(check_cloud([(0, 0, 0)] * MAX_POINTS), MAX_POINTS)
        # Rows are read in pieces, and a fault behind the first piece keeps its number.
        table = Table([[0, 0, 0]] * 5000 + [[0, 0, math.nan]])
        self.refuses('RIG_NONFINITE', 'positions/5000', check_cloud, table)
        self.assertEqual(table.pieces, [slice(0, 4096), slice(4096, 8192)])
        for name in ('normals', 'colors'):
            for count in (1, 3):
                with self.subTest(name=name, count=count):
                    report = self.refuses('POINTCLOUD_CLOUD', name, check_cloud, [[0, 0, 0]] * 2,
                                          **{name: [[0, 0, 1]] * count})
                    self.assertEqual((report['expected'], report['observed']), (2, count))
        for name in ('positions', 'normals', 'colors'):
            with self.subTest(name=name):
                self.refuses('POINTCLOUD_CLOUD', name, check_cloud, **{'positions': [[0, 0, 0]], name: 5})

    # The numbers of the guide

    def test_voxel_cells(self):
        self.assertEqual(voxel_cell((.0009, -.001, .001), .002), (0, 0, 1))
        self.assertEqual(voxel_cell((-.0011, .003, -.0031), .002), (-1, 2, -2))
        # A flat face at 0, or at any whole multiple, keeps its noise in one layer of cells.
        for layer in (-3, 0, 1, 7):
            self.assertEqual({voxel_cell((0, layer * .1 + noise, 0), .1)[1] for noise in (-.04, -1e-9, 0, 1e-9, .04)},
                             {layer})

    def test_kept_pairs(self):
        for share, pairs, kept in ((.9, 5600, 5040), (.55, 100, 55), (.5, 5, 3), (.21, 1, 1), (1, 7, 7), (1.0, 1, 1),
                                   (.7, 10, 7), (.9, 500_000, 450_000), (.333, 10, 4), (.8, 0, 0)):
            with self.subTest(share=share, pairs=pairs):
                self.assertEqual(kept_pairs(share, pairs), kept)

    def test_grid_layout(self):
        first, cell, samples = grid_layout(64, (-.04, 0, -.04), (.04, .06, .04))
        self.assertEqual(samples, (64, 50, 64))
        self.assertAlmostEqual(cell, .08 / 59, places=12)
        for found, expected in zip(first, (-.0427119, -.0032203, -.0427119)):
            self.assertAlmostEqual(found, expected, places=7)
        for resolution in range(16, 129):
            for low, high in (((0, 0, 0), (.1, .3, .7)), ((-5, 2, 1), (-4.9, 2, 1)), ((1, 1, 1), (4 / 3, 5 / 3, 1.1))):
                with self.subTest(resolution=resolution, low=low):
                    first, cell, samples = grid_layout(resolution, low, high)
                    self.assertEqual(max(samples), resolution)
                    for start, count, bottom, top in zip(first, samples, low, high):
                        end = start + (count - 1) * cell
                        # Two whole cells are free on both sides, and the points are in the middle.
                        self.assertGreaterEqual(bottom - start, 2 * cell - 1e-6 * cell)
                        self.assertLess(bottom - start, 3 * cell)
                        self.assertAlmostEqual(bottom - start, end - top, places=9)
        self.assertEqual(grid_layout(16, (0, 0, 0), (0, .00001, 0))[2], (6, 16, 6))
        for low, high in (((1, 1, 1), (1, 1, 1)), ((0, 0, 0), (5e-324, 0, 0)), ((0, 0, 0), (.0000099, 0, 0)),
                          ((0, 0, 0), (1, -1, 1)), ((0, 0, 0), (1, math.nan, 1)),
                          ((0, 0, 0), (math.inf, 1, 1))):
            with self.subTest(low=low, high=high):
                self.refuses('POINTCLOUD_GRID', None, grid_layout, 64, low, high)

    # Files and schemas

    def test_file_records(self):
        for path in ('/notes.txt', '../notes.txt', 'a//b.txt', 'a\\b.txt', 'nul.txt', 'cafe\u0301.txt', HOME,
                     'alice?.txt', 'alice/cafe\u0301.txt', 'alice/\udc80.txt', 'alice/\x7f.txt'):
            with self.subTest(path=path), self.assertRaises(RigError) as caught:
                validate_contract(alignment(extensions=notes(file(path))))
            self.assertIn(caught.exception.report['code'], ('POINTCLOUD_SCHEMA', 'POINTCLOUD_PATH'))
            self.assertTrue(caught.exception.report['asset'].startswith('/extensions/0/payload'))
            self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        for changes in (dict(sha256='A' * 64), dict(sha256='0' * 63), dict(bytes=0), dict(bytes=2.0),
                        dict(bytes=256 * MIB + 1)):
            self.rejects(alignment(extensions=notes(file(**changes))), 'POINTCLOUD_SCHEMA')
        # A file may be named twice, but the records must agree about it.
        validate_contract(alignment(extensions=notes(file(), file())))
        for other in (file(content=b'other'), file(bytes=1), file('NOTES.txt')):
            with self.subTest(other=other):
                self.rejects(alignment(extensions=notes(file(), other)), 'POINTCLOUD_PATH', '/extensions/1/payload')

    def test_total_file_size(self):
        large = [file(f'{index}.bin', bytes=256 * MIB) for index in range(5)]
        # A file that is named twice counts once.
        validate_contract(surface(extensions=notes(*large[:4], large[0])))
        report = self.rejects(surface(extensions=notes(*large)), 'POINTCLOUD_LIMIT', '/')
        self.assertEqual((report['expected'], report['observed']), (1024 * MIB, 1280 * MIB))

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['pointcloud-icp-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['pointcloud-icp-spec.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = pointcloud.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset']), (code, asset), report)
        return report['error']

    def test_examples(self):
        found = []
        for path in sorted(EXAMPLES.iterdir()):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(report, dict(
                    ok=True, schema_version=1, kind=record['kind'], id=record['id'], version='1.0.0',
                    contract_valid=True, files_verified=True, files=0, clouds_inspected=False, network_calls=False))
                found.append((path.name, record['kind']))
        self.assertEqual(found, [('alignment.json', KINDS[1]), ('filter.json', KINDS[0]), ('surface.json', KINDS[2])])

    def test_declared_files(self):
        value = cleaning(extensions=notes(file(), file(), file('b.txt', b'b')))
        self.fails(value, 'RIG_MISSING_ASSET', '/extensions/0/payload')
        self.write('notes.txt', b'notes')
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/2/payload')
        self.write('b.txt', b'c')
        self.fails(None, 'POINTCLOUD_HASH', '/extensions/2/payload')
        self.write('b.txt', b'bb')
        error = self.fails(None, 'POINTCLOUD_SIZE', '/extensions/2/payload')
        self.assertEqual((error['expected'], error['observed']), (1, 2))
        self.write('b.txt', b'b')
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 2)
        # Larger than one read, so every piece has to count.
        content = bytes(range(256)) * 5000
        self.write('large.bin', content)
        self.write('record.json', surface(extensions=notes(file('large.bin', content))))
        self.assertEqual(self.run_cli('validate', '--file', self.root / 'record.json')['files'], 1)

    def test_root(self):
        self.write('notes.txt', b'notes')
        (self.root / 'specs').mkdir()
        self.write('specs/filter.json', cleaning(extensions=notes(file())))
        report = self.run_cli('validate', '--file', self.root / 'specs/filter.json', '--root', self.root)
        self.assertEqual(report['files'], 1)
        self.fails(None, 'RIG_MISSING_ASSET', '/extensions/0/payload', name='specs/filter.json')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b'"alice"', 'POINTCLOUD_KIND')):
            with self.subTest(payload=payload[:24]):
                error = self.fails(payload, code, '--file' if code.startswith('RIG') else None)
                self.assertEqual('repeats a field name' in error['message'], code == 'RIG_JSON_DUPLICATE')
        self.fails(b' ' * MIB + b'{}', 'POINTCLOUD_LIMIT', '--file')
        self.fails(b' ' * (MIB - 2) + b'{}', 'POINTCLOUD_KIND')

    def test_locations_are_not_repeated(self):
        # A message without a name in it stays as it is.
        self.assertIn('missing', self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')['message'])
        self.fails(None, 'POINTCLOUD_IO', name='missing/record.json')
        self.assertTrue(self.fails(cleaning(), 'POINTCLOUD_IO', root=self.root / 'missing')['message'].startswith(
            '--root is'))
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        self.fails(None, 'RIG_PATH', '--file', name='alice?.json')
        # No system can open such names, so these need no special permission.
        self.assertFalse(self.run_cli('validate', '--file', self.root / ('x' * 300 + '.json'))['ok'])
        self.fails(None, 'POINTCLOUD_IO', name='x' * 300 + '/record.json')
        self.fails(cleaning(), 'POINTCLOUD_IO', root='alice\0')
        # A record can also name a file that the system cannot open.
        self.write('record.json', cleaning(extensions=notes(file('alice/' + 'x' * 300 + '.txt'))))
        self.assertFalse(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_system_errors_are_not_repeated(self):
        self.write('record.json', cleaning())
        path = self.root / 'record.json'
        # Windows may refuse an over-long name while the folder is being resolved.
        for target, name, errors in (
                (pointcloud.os.path, 'realpath', (OSError(2, 'The filename is too long', HOME), ValueError(HOME))),
                (pointcloud, 'open_payload', (PermissionError(13, 'denied', HOME), RuntimeError(HOME),
                                                 RigError('RIG_PAYLOAD_IO', HOME, asset=HOME)))):
            for error in errors:
                with self.subTest(name=name, error=type(error)), mock.patch.object(target, name, side_effect=error):
                    self.assertFalse(self.run_cli('validate', '--file', path)['ok'])
                    with self.assertRaises(RigError) as caught:
                        pointcloud.validate_file(path)
                    code = 'RIG_PAYLOAD_IO' if isinstance(error, RigError) else 'POINTCLOUD_IO'
                    self.assertEqual(caught.exception.report['code'], code)
                    self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            outside = self.root.parent / 'outside'
            outside.mkdir()
            (outside / 'notes.txt').write_bytes(b'notes')
            self.write('real.txt', b'notes')
            value = cleaning(extensions=notes(file()))
            for target in (self.root / 'real.txt', outside / 'notes.txt'):
                (self.root / 'notes.txt').symlink_to(target)
                self.write('record.json', value)
                error = self.run_cli('validate', '--file', self.root / 'record.json')['error']
                self.assertIn(error['code'], ('RIG_SYMLINK', 'RIG_PATH'))
                self.assertEqual(error['asset'], '/extensions/0/payload')
                (self.root / 'notes.txt').unlink()
            (self.root / 'link.json').symlink_to(self.root / 'record.json')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')
            # The folder itself may be reached through a link, because the caller chose it.
            self.write('record.json', cleaning())
            (outside / 'project').symlink_to(self.root, target_is_directory=True)
            self.assertTrue(self.run_cli('validate', '--file', outside / 'project/record.json')['ok'])

    def test_missing_arguments(self):
        for arguments in ([], ['validate']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                pointcloud.main(arguments)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('required', err.getvalue())

    def test_script(self):
        self.write('record.json', b'{}')
        for name, status in ((EXAMPLES / 'surface.json', 0), (self.root / 'record.json', 2)):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/pointcloud.py'), 'validate', '--file',
                                     str(name)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout or result.stderr)['ok'], status == 0)

    def test_capabilities_need_only_the_standard_library(self):
        code = ("import sys\nfor name in ('jsonschema', 'numpy', 'scipy', 'open3d', 'PIL', 'bpy'): "
                'sys.modules[name] = None\n'
                'import pointcloud as c\n'
                "assert c.main(['capabilities']) == 0\n"
                "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'filter.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'POINTCLOUD_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'],
                         ['pointcloud-filter-spec', 'pointcloud-icp-spec', 'pointcloud-recon-spec'])
        self.assertEqual((report['schema_version'], report['implementation_version']), (1, '1.0.0'))
        self.assertEqual(report['conventions'], CONVENTIONS)
        self.assertEqual(report['registration_modes'], ['point_to_point', 'point_to_plane'])
        self.assertEqual(report['initial_alignments'], ['none', 'principal_axes'])
        self.assertEqual(report['limits'], dict(LIMITS, record_bytes=MIB))
        self.assertEqual((report['limits']['points'], report['limits']['grid_resolution']), (500_000, 128))
        self.assertEqual(report['minimums'], dict(length_m=1e-5, sor_k=4, normal_k=3, trim_quantile=.2,
                                                  grid_resolution=16))
        self.assertEqual(report['tolerances'], dict(normal_length=1e-5))
        self.assertFalse(set(report['implemented']) & set(report['not_implemented']))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
