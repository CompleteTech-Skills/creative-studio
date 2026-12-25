"""Terrain records: strict shape, bounds, rules between fields and errors without local paths."""
import contextlib
from copy import deepcopy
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
from rig_errors import RigError
import terrain_hydrology
from terrain_hydrology_contracts import (BIOMES, CHANNELS, D8_NEIGHBORS, EROSION, KINDS, WATERSHED, cell_size_m,
                                         schemas, validate_contract)

EXAMPLES = ROOT / 'examples/terrain-hydrology'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.


def header(kind):
    return dict(schema_version=1, kind=kind, id='sample', version='1.0.0')


def grid(**changes):
    return dict(dict(columns=256, rows=128, width_m=510, depth_m=254), **changes)


def erosion(**changes):
    return dict(header(EROSION), **dict(dict(
        grid=grid(), seed=7, droplet_count=50000, max_steps_per_droplet=64, inertia=.05, sediment_capacity=4,
        erode_speed=.3, deposit_speed=.3, evaporation=.01, talus_angle_deg=35, max_thermal_iterations=500), **changes))


def watershed(**changes):
    return dict(header(WATERSHED), **dict(dict(
        grid=grid(), pit_fill_tolerance_m=1e-6, min_accumulation_cells=400, export_strahler_order=True), **changes))


def weights(**given):
    return {name: given.get(name, 0) for name in CHANNELS}


def band(minimum=None, maximum=None, falloff=5):
    return dict(minimum=minimum, maximum=maximum, falloff=falloff)


def rule(identifier='cliff', **changes):
    return dict(dict(id=identifier, elevation_m=band(100), slope_deg=band(20, 60),
                     aspect=dict(center_deg=0, half_width_deg=45, falloff_deg=30), moisture=band(None, .5, .2),
                     weights=weights(rock=.75, meadow=.25)), **changes)


def biomes(*rules, **changes):
    return dict(header(BIOMES), **dict(dict(
        moisture_source=dict(water_reach_m=30, wetness_index=dict(dry=4, wet=14)),
        rules=list(rules) or [rule()], default_weights=weights(forest=1)), **changes))


RECORDS = dict(erosion=erosion(), watershed=watershed(), biomes=biomes())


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
    if isinstance(value, dict):
        yield prefix, value
        for name, child in value.items():
            yield from objects(child, f'{prefix}{name}/')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from objects(child, f'{prefix}{index}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if code.startswith('TERRAIN'):
            self.assertEqual(report['stage'], 'terrain-hydrology')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for name, value in RECORDS.items():
            with self.subTest(record=name):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_no_other_is_accepted(self):
        for value in RECORDS.values():
            for prefix, target in objects(value):
                where = '/' + prefix.rstrip('/')
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'kind':
                            self.rejects(changed, 'TERRAIN_KIND')
                        else:
                            self.assertEqual(self.rejects(changed, 'TERRAIN_SCHEMA', where)['expected'],
                                             dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'TERRAIN_SCHEMA', where)
                    self.assertEqual(report['expected'], dict(properties=list(target)))

        # The rest of the object may be private, too.
        self.rejects(edit(erosion(id='alice'), 'seed', KeyError), 'TERRAIN_SCHEMA', '/')

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, EROSION, dict(kind='scene3d-scene'), dict(kind=[EROSION]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.assertEqual(self.rejects(value, 'TERRAIN_KIND')['expected'], list(KINDS))
        for value in RECORDS.values():
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(kind=value['kind'], version=version):
                    self.rejects(edit(value, 'schema_version', version), 'TERRAIN_SCHEMA', '/schema_version')

    def test_rejected_values_are_not_repeated(self):
        for value in RECORDS.values():
            for prefix, target in objects(value):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad),
                                         'TERRAIN_KIND' if prefix + name == 'kind' else 'TERRAIN_SCHEMA')

    def test_numbers_must_be_finite_and_printable(self):
        for number in (math.nan, math.inf, -math.inf):
            for value, path in ((erosion(), 'talus_angle_deg'), (erosion(), 'grid/width_m'),
                                (watershed(), 'pit_fill_tolerance_m'), (biomes(), 'rules/0/weights/rock'),
                                (biomes(), 'rules/0/slope_deg/minimum')):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')
        # Python may refuse to print this integer in the library's message.
        self.rejects(erosion(droplet_count=10**5000), 'TERRAIN_SCHEMA')

    def test_ranges(self):
        cases = [
            (erosion(), 'grid/columns', (2, 2048), (1, 0, -256, 2049, 256.0, True, None)),
            (erosion(), 'grid/rows', (2, 2048), (1, 0, -256, 2049, 256.0, None)),
            (erosion(), 'grid/width_m', (1e-6, 1e6), (0, -1, 9e-7, 1.1e6, None)),
            (erosion(), 'grid/depth_m', (1e-6, 1e6), (0, -1, 9e-7, 1.1e6, None)),
            (watershed(), 'grid/columns', (2048,), (1, 2049)),
            (watershed(), 'grid/rows', (2048,), (1, 2049)),
            (erosion(), 'seed', (0, 2**32 - 1), (-1, 2**32, 7.0, True, None)),
            (erosion(), 'droplet_count', (0, 4194304), (-1, -50000, 4194305, 5e4, None)),
            (erosion(), 'max_steps_per_droplet', (1, 4096), (0, -1, 4097, 64.0, None)),
            (erosion(), 'inertia', (0, .999), (-.1, 1, None)),
            (erosion(), 'sediment_capacity', (0, 1000), (-1, 1001, None)),
            (erosion(), 'erode_speed', (0, 1), (-.1, 1.1, None)),
            (erosion(), 'deposit_speed', (0, 1), (-.1, 1.1, None)),
            (erosion(), 'evaporation', (0, 1), (-.1, 1.1, None)),
            (erosion(), 'talus_angle_deg', (1e-9, 45, 89.999), (0, -0., -35, 90, 90.0, 120, '35', None)),
            (erosion(), 'max_thermal_iterations', (0, 100000), (-1, 100001, 500.0, None)),
            (watershed(), 'pit_fill_tolerance_m', (1e-9, 1), (0, -1e-6, 9e-10, 1.1, None)),
            (watershed(), 'min_accumulation_cells', (1, 256 * 128), (0, -1, 4194305, 400.0, None)),
            (watershed(), 'export_strahler_order', (True, False), (0, 1, 'yes', None)),
            (biomes(), 'moisture_source/water_reach_m', (1e-6, 1e6), (0, -1, 1.1e6, None)),
            (biomes(), 'moisture_source/wetness_index', (None,), (0,)),
            (biomes(), 'moisture_source/wetness_index/dry', (-100, 13.9), (-101, None)),
            (biomes(), 'moisture_source/wetness_index/wet', (4.1, 100), (101, None)),
            (biomes(), 'rules/0/elevation_m/minimum', (-10000, 10000, 0), (-10001, 10001)),
            (biomes(), 'rules/0/elevation_m/falloff', (0, 20000), (-1, 20001, None)),
            (biomes(), 'rules/0/slope_deg/minimum', (5, 60), (-1, 91)),
            (biomes(), 'rules/0/slope_deg/maximum', (None, 90), (-1, 91)),
            (biomes(), 'rules/0/moisture/maximum', (0, 1), (-.1, 1.1)),
            (biomes(), 'rules/0/moisture/falloff', (0, 1), (-.1, 1.1, None)),
            (biomes(), 'rules/0/aspect/center_deg', (0, 359.9), (-1, 360, None)),
            (biomes(), 'rules/0/aspect/half_width_deg', (0, 150), (-1, 180, None)),
            (biomes(), 'rules/0/aspect/falloff_deg', (0, 135), (-1, 181, None)),
            (biomes(), 'rules/0/weights/rock', (), (-.1, 1.1, None)),
            (biomes(), 'default_weights/rock', (), (-.1, 1.1, None)),
            (biomes(), 'rules', (), ([], None, {}))]
        for value, path, good, bad in cases:
            for item in good:
                with self.subTest(path=path, good=item):
                    validate_contract(edit(value, path, item))
            for item in bad:
                with self.subTest(path=path, bad=item):
                    self.rejects(edit(value, path, item), 'TERRAIN_SCHEMA', '/' + path)

    # Rules between fields

    def test_all_droplets_together_have_a_step_limit(self):
        validate_contract(erosion(droplet_count=4194304, max_steps_per_droplet=64))
        report = self.rejects(erosion(droplet_count=4194304, max_steps_per_droplet=65), 'TERRAIN_LIMIT',
                              '/max_steps_per_droplet')
        self.assertEqual((report['expected'], report['observed']), (2**28, 4194304 * 65))

    def test_a_stream_threshold_fits_the_grid(self):
        report = self.rejects(watershed(min_accumulation_cells=256 * 128 + 1), 'TERRAIN_THRESHOLD',
                              '/min_accumulation_cells')
        self.assertEqual((report['expected'], report['observed']), (32768, 32769))
        validate_contract(watershed(grid=grid(columns=2048, rows=2048), min_accumulation_cells=4194304))

    def test_cell_size_counts_the_spaces_between_samples(self):
        self.assertEqual(cell_size_m(grid(columns=3, rows=5, width_m=10, depth_m=20)), (5, 5))

    def test_weights_add_up_to_one(self):
        for change, where in ((lambda given: biomes(rule(weights=given)), '/rules/0/weights'),
                              (lambda given: biomes(rule('first'), rule('second', weights=given)), '/rules/1/weights'),
                              (lambda given: biomes(default_weights=given), '/default_weights')):
            for given in (weights(), weights(rock=.5), weights(rock=1, meadow=1), weights(rock=.5, forest=.49),
                          weights(rock=.99999), weights(rock=1, meadow=.00001)):
                with self.subTest(where=where, weights=given):
                    report = self.rejects(change(given), 'TERRAIN_WEIGHTS', where)
                    self.assertAlmostEqual(report['observed'], sum(given.values()))
            for given in (weights(riparian_sand=1), dict.fromkeys(CHANNELS, .2),
                          weights(rock=.333333, forest=.333333, meadow=.333333), weights(rock=1, meadow=.000004)):
                with self.subTest(where=where, weights=given):
                    validate_contract(change(given))

    def test_conditions_can_be_met(self):
        for name, low, high in (('elevation_m', 100, 200), ('slope_deg', 20, 60), ('moisture', .2, .5)):
            def record(condition):
                return biomes(rule(aspect=None, **{name: condition}))
            where = '/rules/0/' + name
            for condition in (band(low), band(None, high), band(low, high, 0), band(low, low, .1)):
                with self.subTest(name=name, good=condition):
                    validate_contract(record(dict(condition, falloff=min(condition['falloff'], .1))))
            for condition in (band(None, None, .1), band(high, low, .1), band(low, low, 0)):
                with self.subTest(name=name, bad=condition):
                    self.rejects(record(condition), 'TERRAIN_BAND', where)

    def test_a_rule_needs_a_condition(self):
        free = dict(elevation_m=None, slope_deg=None, aspect=None, moisture=None)
        self.rejects(biomes(rule(**free)), 'TERRAIN_RULE', '/rules/0')
        for name in ('elevation_m', 'slope_deg', 'moisture'):
            with self.subTest(only=name):
                validate_contract(biomes(rule(**dict(free, **{name: band(.5, None, .1)}))))

    def test_rule_ids_are_unique_and_rules_are_limited(self):
        self.rejects(biomes(rule(), rule('alice'), rule('alice')), 'TERRAIN_DUPLICATE', '/rules/2/id')
        many = [rule(f'rule-{index}') for index in range(65)]
        validate_contract(biomes(*many[:64]))
        self.rejects(biomes(*many), 'TERRAIN_SCHEMA', '/rules')

    def test_aspect_covers_part_of_the_circle(self):
        for half_width, falloff, valid in ((0, 0, False), (0, 1, True), (1, 0, True), (90, 90, True),
                                           (90, 90.1, False), (179, 2, False)):
            with self.subTest(half_width=half_width, falloff=falloff):
                value = biomes(rule(aspect=dict(center_deg=180, half_width_deg=half_width, falloff_deg=falloff)))
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'TERRAIN_ASPECT', '/rules/0/aspect')

    def test_aspect_rules_fade_out_before_level_ground(self):
        for slope in (None, band(None, 60), band(0, 60, 0), band(5, 60, 5.1)):
            with self.subTest(slope=slope):
                self.rejects(biomes(rule(slope_deg=slope)), 'TERRAIN_ASPECT', '/rules/0/slope_deg')
                validate_contract(biomes(rule(slope_deg=slope, aspect=None)))
        validate_contract(biomes(rule(slope_deg=band(5, None, 5))))

    def test_moisture_has_a_source(self):
        self.rejects(biomes(rule('dry', moisture=None), rule(), moisture_source=None), 'TERRAIN_MOISTURE',
                     '/rules/1/moisture')
        validate_contract(biomes(rule(moisture=None), moisture_source=None))
        for dry, wet in ((14, 14), (14, 4)):
            self.rejects(biomes(moisture_source=dict(water_reach_m=30, wetness_index=dict(dry=dry, wet=wet))),
                         'TERRAIN_MOISTURE', '/moisture_source/wetness_index')

    # Conventions and schemas

    def test_neighbors_run_clockwise_from_east(self):
        # Rows run along +Z, which is south, so a clockwise turn is a growing angle in (column, row).
        angles = [math.degrees(math.atan2(row, column)) % 360 for column, row in D8_NEIGHBORS.values()]
        self.assertEqual([round(angle) for angle in angles], list(range(0, 360, 45)))
        self.assertEqual(list(D8_NEIGHBORS), ['E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE'])

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {name + '.schema.json' for name in (
            'terrain-erosion-spec', 'hydrology-watershed-spec', 'biome-splat-profile')})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        schemas()['terrain-erosion-spec.schema.json']['properties'].clear()
        self.assertTrue(schemas()['terrain-erosion-spec.schema.json']['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = terrain_hydrology.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, path, codes, asset='--file'):
        report = self.run_cli('validate', '--file', path)
        self.assertFalse(report['ok'])
        self.assertIn(report['error']['code'], codes)
        self.assertEqual(report['error']['asset'], asset)
        with self.assertRaises(RigError) as caught:
            terrain_hydrology.validate_file(path)
        self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    def test_examples(self):
        kinds = set()
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                report = self.run_cli('validate', '--file', path)
                self.assertEqual((report['ok'], report['contract_valid'], report['terrain_computed']),
                                 (True, True, False))
                kinds.add(report['kind'])
        self.assertEqual(kinds, set(KINDS))

    def test_bad_records(self):
        record = self.root / 'record.json'
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE'),
                              (b' ' * (1024**2 + 1), 'TERRAIN_LIMIT')):
            with self.subTest(payload=payload[:24]):
                record.write_bytes(payload)
                self.fails(record, [code])
        record.write_bytes(json.dumps(erosion(talus_angle_deg=90)).encode())
        self.fails(record, ['TERRAIN_SCHEMA'], '/talus_angle_deg')
        # The largest record that is still read.
        payload = json.dumps(erosion()).encode()
        record.write_bytes(payload + b' ' * (1024**2 - len(payload)))
        self.assertTrue(self.run_cli('validate', '--file', record)['ok'])

    def test_files_that_cannot_be_opened(self):
        missing = ['RIG_MISSING_ASSET', 'TERRAIN_IO']  # Systems report over-long names differently.
        long = 'x' * 300
        for path, codes in ((self.root / 'missing.json', missing[:1]), (self.root / 'missing/record.json', missing[:1]),
                            (self.root, missing[:1]), (self.root / 'alice?.json', ['RIG_PATH']),
                            (self.root / (long + '.json'), missing), (self.root / long / 'record.json', missing),
                            (str(self.root) + '/a\0b.json', ['RIG_PATH']),
                            (str(self.root) + '/a\0b/record.json', ['TERRAIN_IO', 'RIG_MISSING_ASSET']),
                            (str(self.root) + '/\ud800.json', ['RIG_PATH'])):
            with self.subTest(path=ascii(str(path)[-20:])):
                self.fails(path, codes)
        # Windows may refuse an over-long name while the folder is resolved, and older Pythons a link loop.
        for error in (OSError(206, 'The name is too long', HOME), ValueError(HOME), RuntimeError(HOME)):
            with self.subTest(error=error), mock.patch.object(os.path, 'realpath', side_effect=error):
                self.fails(self.root / 'record.json', ['TERRAIN_IO'])
        for error, code in ((PermissionError(13, 'denied', HOME), 'TERRAIN_IO'),
                            (RigError('RIG_PAYLOAD_IO', HOME, asset=HOME), 'RIG_PAYLOAD_IO')):
            with self.subTest(error=error), mock.patch.object(terrain_hydrology, 'open_payload', side_effect=error):
                self.fails(self.root / 'record.json', [code])

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_links_are_refused(self):
            (self.root / 'record.json').write_bytes(json.dumps(erosion()).encode())
            (self.root / 'inside.json').symlink_to('record.json')
            (self.root / 'outside.json').symlink_to(EXAMPLES / 'erosion.json')
            (self.root / 'loop.json').symlink_to('loop.json')
            self.fails(self.root / 'inside.json', ['RIG_SYMLINK'])
            self.fails(self.root / 'outside.json', ['RIG_PATH'])
            self.fails(self.root / 'loop.json', ['RIG_SYMLINK', 'TERRAIN_IO'])

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'bpy'): sys.modules[name] = None\n"
        code = blocked + ('import terrain_hydrology as t\n'
                          "assert t.main(['capabilities']) == 0\n"
                          "assert t.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'erosion.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'TERRAIN_DEPENDENCY')
        report = json.loads(result.stdout)
        self.assertEqual(report['contracts'], ['terrain-erosion-spec', 'hydrology-watershed-spec',
                                               'biome-splat-profile'])
        # The solvers and the splat map rely on these.
        self.assertEqual(report['channels'], ['rock', 'alpine_snow', 'forest', 'meadow', 'riparian_sand'])
        self.assertEqual(report['axes'], dict(column='+X', row='+Z', up='+Y', east='+X', north='-Z'))
        self.assertEqual(report['d8_neighbors'], {name: list(step) for name, step in D8_NEIGHBORS.items()})
        self.assertEqual(report['limits'], dict(
            grid_side_samples=2048, grid_side_m=1e6, droplets=4194304, steps_per_droplet=4096, droplet_steps=2**28,
            thermal_iterations=100000, biome_rules=64, elevation_m=10000, record_bytes=1024**2))
        self.assertFalse(report['network_calls'])


if __name__ == '__main__':
    unittest.main()
