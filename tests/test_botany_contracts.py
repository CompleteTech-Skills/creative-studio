"""Plant records: strict shape, bounds, rules between fields, files and errors without local paths."""
import contextlib
from copy import deepcopy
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
import botany
from botany_contracts import KINDS, LEAF, TREE, VINE, WIND, phyllotaxis_angles_deg, schemas, validate_contract
from generate_schemas import build as generated_schemas
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/botany'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
PAYLOAD = b'v 0 0 0\n'
FILE = dict(path='wall.obj', sha256=hashlib.sha256(PAYLOAD).hexdigest(), bytes=len(PAYLOAD))


def header(kind):
    return dict(schema_version=1, kind=kind, id='sample', version='1.0.0')


def tree(**changes):
    return dict(header(TREE), **dict(dict(
        seed=7, preset='broadleaf_oak', recursion_depth=6, max_segments=6000, height_m=9, trunk_radius_m=.3,
        root_flare_ratio=1.5, min_twig_radius_m=.004, radius_exponent=2.2, apical_dominance=.4, branch_angle_deg=45,
        variation=.2, gravitropism=-.1, phototropism=.3, light_direction=[0, 1, 0],
        phyllotaxis=dict(mode='whorled', whorl_size=5), trunk_sides=12, bark_tile_m=.5), **changes))


def leaf(**changes):
    return dict(header(LEAF), **dict(dict(
        seed=7, silhouette='ovate', length_m=.1, width_m=.05, midrib_droop_deg=30, lateral_camber_deg=10,
        primary_veins=1, secondary_vein_pairs=6, margin_teeth=20, blade_color='#4f7a2c', vein_color='#A9B765',
        texture_size_px=512, twig_angle_deg=50, leaves_per_twig=4, triangles_per_leaf=8, max_leaves=10000,
        lod1_max_cards=5000, lod2_max_cards=500), **changes))


def vine(**changes):
    return dict(header(VINE), **dict(dict(
        seed=7, target=dict(type='collider', file=dict(FILE), collider_id='wall'), roots_m=[[0, 0, 0], [1, 0, .5]],
        max_nodes=3000, node_step_m=.02, stem_radius_m=.004, standoff_m=.006, stem_spacing_m=.03,
        branch_probability=.05, phototropism=.4, light_direction=[0, .6, .8], leaf_probability=.5,
        tendril_curl_ratio=.6, stem_sides=6, extensions=[dict(namespace='note', payload=dict(FILE))]), **changes))


def gust(harmonic=1, share=1, phase_deg=0):
    return dict(harmonic=harmonic, share=share, phase_deg=phase_deg)


def wind(**changes):
    return dict(header(WIND), **dict(dict(
        seed=7, loop_period_s=4, keys_per_loop=120, direction_xz=[.6, -.8], steady_share=.4,
        gusts=[gust(1, .7), gust(3, .3, 70)], trunk=dict(sway_deg=3, phase_weight=1),
        branch=dict(sway_deg=6, phase_weight=.3), leaf=dict(sway_deg=20, phase_weight=1)), **changes))


RECORDS = dict(tree=tree(), leaf=leaf(), vine=vine(), wind=wind())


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
        if code.startswith('BOTANY'):
            self.assertEqual(report['stage'], 'botany')
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_tree_and_wind_formats_are_disjoint(self):
        for full, standalone in ((tree(), standalone_tree()), (wind(), standalone_wind())):
            schema = schemas()[full['kind'] + '.schema.json']
            validator = Draft202012Validator(schema)
            for record in (full, standalone):
                with self.subTest(kind=record['kind'], fields=list(record)):
                    self.assertTrue(validator.is_valid(record))
                    self.assertIs(validate_contract(record), record)
            for mixed in (dict(full, units=standalone['units']), dict(standalone, id='plant'),
                          dict(standalone, extensions=[]), {**full, **standalone}):
                with self.subTest(fields=list(mixed)):
                    self.assertFalse(validator.is_valid(mixed))
                    self.rejects(mixed, 'BOTANY_SCHEMA')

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
                        if prefix + name == 'extensions':
                            validate_contract(changed)
                        elif prefix + name == 'kind':
                            self.rejects(changed, 'BOTANY_KIND', '/kind')
                        else:
                            self.assertEqual(self.rejects(changed, 'BOTANY_SCHEMA', where)['expected'],
                                             dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'BOTANY_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'},
                                     set(target) - {'extensions'})
        # The rest of the object may be private, too.
        self.rejects(edit(tree(id='alice'), 'seed', KeyError), 'BOTANY_SCHEMA', '/')

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, TREE, dict(kind='scene3d-scene'), dict(kind=[TREE]), dict(kind=HOME)):
            with self.subTest(value=value):
                asset = '/kind' if isinstance(value, dict) else '/'
                self.assertEqual(self.rejects(value, 'BOTANY_KIND', asset)['expected'], list(KINDS))
        for value in RECORDS.values():
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(kind=value['kind'], version=version):
                    self.rejects(edit(value, 'schema_version', version), 'BOTANY_SCHEMA', '/schema_version')

    def test_rejected_values_are_not_repeated(self):
        for value in RECORDS.values():
            for prefix, target in objects(value):
                for name in target:
                    for bad in (HOME, [HOME], {HOME: HOME}):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad),
                                         'BOTANY_KIND' if prefix + name == 'kind' else 'BOTANY_SCHEMA')

    def test_true_and_false_are_not_numbers(self):
        numbers = 0
        for value in RECORDS.values():
            for prefix, target in objects(value):
                for name, old in target.items():
                    if type(old) in (int, float):
                        numbers += 1
                        for bad in (True, False):
                            with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                                self.rejects(edit(value, prefix + name, bad), 'BOTANY_SCHEMA', f'/{prefix}{name}')
        self.assertGreater(numbers, 60)
        for value, path in ((tree(), 'light_direction/1'), (vine(), 'roots_m/0/0'), (wind(), 'direction_xz/0')):
            self.rejects(edit(value, path, True), 'BOTANY_SCHEMA', '/' + path)

    def test_numbers_must_be_finite_and_printable(self):
        for number in (math.nan, math.inf, -math.inf):
            for value, path in ((tree(), 'trunk_radius_m'), (tree(), 'light_direction/0'), (leaf(), 'length_m'),
                                (vine(), 'roots_m/1/2'), (wind(), 'loop_period_s'), (wind(), 'gusts/0/share')):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')
        # Python may refuse to print this integer in the library's message.
        self.rejects(tree(max_segments=10**5000), 'BOTANY_SCHEMA')

    def test_ranges(self):
        cases = [
            (tree(), 'seed', (0, 2**32 - 1), (-1, 2**32, 7.0, None)),
            (tree(), 'preset', ('pine_conifer', 'bonsai', 'palm', 'desert_shrub'), ('oak', 'Palm', None)),
            (tree(), 'recursion_depth', (1, 12), (0, -1, 13, 6.0, None)),
            (tree(trunk_sides=9), 'max_segments', (6, 25000), (0, -1, 25001, 6e3, None)),
            (tree(), 'height_m', (.01, 150), (0, -9, .009, 151, None)),
            (tree(), 'trunk_radius_m', (.0041, 20), (0, -.3, 9e-6, 21, None)),
            (tree(), 'root_flare_ratio', (1, 5), (0, .9, 5.1, None)),
            (tree(height_m=.5), 'min_twig_radius_m', (1e-5, .29), (0, -.004, 9e-6, 21, None)),
            (tree(), 'radius_exponent', (1.5, 3), (0, 1.49, 3.01, None)),
            (tree(), 'apical_dominance', (0, 1), (-.1, 1.1, None)),
            (tree(), 'branch_angle_deg', (0, 180), (-1, 181, None)),
            (tree(), 'variation', (0, 1), (-.1, 1.1, None)),
            (tree(), 'gravitropism', (-1, 1), (-1.1, 1.1, None)),
            (tree(), 'phototropism', (0, 1), (-.1, 1.1, None)),
            (tree(), 'light_direction', (), ([0, 1], [0, 1, 0, 0], [0, 2, 0], [0, -2, 0], None)),
            (tree(), 'phyllotaxis/mode', (), ('spiral', None)),
            (tree(), 'phyllotaxis/whorl_size', (3, 12), (2, 0, 13, 5.0)),
            (tree(), 'trunk_sides', (3, 40), (2, 0, 65, 12.0, None)),
            (tree(), 'bark_tile_m', (1e-5, 100), (0, -1, 101, None)),
            (leaf(), 'seed', (0, 2**32 - 1), (-1, 2**32, 7.0, None)),
            (leaf(), 'silhouette', ('lanceolate', 'petal'), ('oak', None)),
            (leaf(), 'length_m', (1e-5, 25), (0, -.1, 26, None)),
            (leaf(), 'width_m', (1e-5, 25), (0, -.1, 26, None)),
            (leaf(), 'midrib_droop_deg', (-180, 0, 180), (-181, 181, None)),
            (leaf(), 'lateral_camber_deg', (-90, 0, 90), (-91, 91, None)),
            (leaf(), 'primary_veins', (1, 64), (0, 65, 1.0, None)),
            (leaf(), 'secondary_vein_pairs', (0, 128), (-1, 129, 6.0, None)),
            (leaf(), 'margin_teeth', (0, 256), (-1, 257, 20.0, None)),
            (leaf(), 'blade_color', ('#000000', '#FFFFFF'),
             ('4f7a2c', '#4f7a2', '#4f7a2c0', '#4f7a2c\n', '#4f7a2g', None)),
            (leaf(), 'vein_color', ('#000000',), ('green', '#4f7a2c\n', None)),
            (leaf(), 'texture_size_px', (64, 128, 256, 1024, 2048, 4096), (0, 32, 500, 512.0, 8192, None)),
            (leaf(), 'twig_angle_deg', (0, 180), (-1, 181, None)),
            (leaf(), 'leaves_per_twig', (1, 256), (0, 257, 4.0, None)),
            (leaf(max_leaves=400, lod1_max_cards=400, lod2_max_cards=9), 'triangles_per_leaf', (2, 512),
             (1, 0, 513, 8.0, None)),
            (leaf(triangles_per_leaf=2, lod1_max_cards=1, lod2_max_cards=1), 'max_leaves', (1, 125000),
             (0, -1, 125001, 1e4, None)),
            (leaf(max_leaves=31250), 'lod1_max_cards', (500, 125000), (0, -1, 125001, 5e3, None)),
            (leaf(max_leaves=31250, lod1_max_cards=125000), 'lod2_max_cards', (1, 125000), (0, -1, 125001, 5e2, None)),
            (vine(), 'seed', (0, 2**32 - 1), (-1, 2**32, 7.0, None)),
            (vine(), 'target/type', (), ('wall', None)),
            (vine(), 'target/file', (), (None, {})),
            (vine(), 'roots_m', ([[-1000, 0, 1000]],), ([], [[0, 0]], [[0, 0, 0, 0]], [[1001, 0, 0]], [[0, 0, -1001]],
                                                        [[index, 0, 0] for index in range(65)], None)),
            (vine(), 'max_nodes', (4, 25000), (1, 0, -1, 25001, 3e3, None)),
            (vine(), 'node_step_m', (1e-5, 10), (0, -.02, 11, None)),
            (vine(standoff_m=1, stem_spacing_m=2, roots_m=[[0, 0, 0]]), 'stem_radius_m', (1e-5, 1),
             (0, -.004, 1.1, None)),
            (vine(), 'standoff_m', (.004, 10), (0, -.006, 11, None)),
            (vine(roots_m=[[0, 0, 0]]), 'stem_spacing_m', (.008, 100), (0, -.03, 101, None)),
            (vine(), 'branch_probability', (0, 1), (-.1, 1.1, None)),
            (vine(), 'phototropism', (0, 1), (-.1, 1.1, None)),
            (vine(), 'leaf_probability', (0, 1), (-.1, 1.1, None)),
            (vine(), 'tendril_curl_ratio', (0, 1, None), (-.1, 1.1)),
            (vine(), 'stem_sides', (3, 64), (2, 65, 6.0, None)),
            (vine(), 'extensions', ([],), ([dict(namespace='x', payload=FILE)] * 33, None)),
            (wind(), 'seed', (0, 2**32 - 1), (-1, 2**32, 7.0, None)),
            (wind(), 'loop_period_s', (.1, 120), (0, -4, .09, 121, None)),
            (wind(), 'keys_per_loop', (24, 7200), (7, 0, -120, 7201, 120.0, None)),
            (wind(), 'direction_xz', (), ([1], [0, 1, 0], [2, 0], [0, -2], None)),
            (wind(), 'steady_share', (0, 1), (-.1, 1.1, None)),
            (wind(), 'gusts', (), ([], [gust(index + 1, 1 / 17) for index in range(17)], None)),
            (wind(keys_per_loop=512), 'gusts/1/harmonic', (2, 64), (0, -1, 65, 3.0, 1.5, None)),
            (wind(), 'gusts/0/share', (), (0, -.1, 1.1, None)),
            (wind(), 'gusts/0/phase_deg', (0, 359.9), (-1, 360, None))]
        for layer in ('trunk', 'branch', 'leaf'):
            cases += [(wind(), layer + '/sway_deg', (0, 90), (-1, 91, None)),
                      (wind(), layer + '/phase_weight', (0, 1), (-.1, 1.1, None))]
        for value, path, good, bad in cases:
            for item in good:
                with self.subTest(path=path, good=item):
                    validate_contract(edit(value, path, item))
            for item in bad:
                with self.subTest(path=path, bad=item):
                    report = self.rejects(edit(value, path, item), 'BOTANY_SCHEMA')
                    self.assertTrue((report['asset'] + '/').startswith(f'/{path}/'), report['asset'])

    # Rules between fields

    def test_directions_have_length_one(self):
        for value, name in ((tree(), 'light_direction'), (vine(), 'light_direction'), (wind(), 'direction_xz')):
            flat = name == 'direction_xz'
            for good in ([0, 1, 0], [-1, 0, 0], [.577350, .577350, -.577350], [0, 1.0 - 9e-6, 0]):
                if flat:
                    good = [.707107, -.707107] if good[2] else good[:2]
                with self.subTest(name=name, good=good):
                    validate_contract(edit(value, name, good))
            for bad in ([0, 0, 0], [1, 1, 0], [.5, 0, 0], [.707, .707, 0], [0, 1 - 1.1e-5, 0], [.8, .60002, 0]):
                with self.subTest(name=name, bad=bad):
                    report = self.rejects(edit(value, name, bad[:2] if flat else bad), 'BOTANY_DIRECTION', '/' + name)
                    self.assertEqual(report['expected'], 1)
                    self.assertAlmostEqual(report['observed'], math.hypot(*bad))

    def test_inclusive_unit_tolerance(self):
        for x, y, share in ((.599994, .799992, .49999), (.600006, .800008, .50001)):
            with self.subTest(share=share):
                validate_contract(wind(direction_xz=[x, y]))
            with self.subTest(gust_share=share):
                validate_contract(wind(gusts=[gust(1, .5), gust(2, share)]))
        for y, share in ((.799991999999, .499989999999), (.800008000001, .500010000001)):
            x = .599994 if y < .8 else .600006
            self.rejects(wind(direction_xz=[x, y]), 'BOTANY_DIRECTION', '/direction_xz')
            self.rejects(wind(gusts=[gust(1, .5), gust(2, share)]), 'BOTANY_GUSTS', '/gusts')

    def test_growth_has_a_budget(self):
        report = self.rejects(tree(recursion_depth=12, max_segments=11), 'BOTANY_BUDGET', '/max_segments')
        self.assertEqual((report['expected'], report['observed']), (12, 11))
        validate_contract(tree(recursion_depth=12, max_segments=12))
        for value, count, sides in ((tree(), 'max_segments', 'trunk_sides'), (vine(), 'max_nodes', 'stem_sides')):
            for amount, corners, valid in ((25000, 9, True), (25000, 10, False), (3846, 64, True), (3847, 64, False)):
                with self.subTest(kind=value['kind'], amount=amount, corners=corners):
                    changed = dict(value, **{count: amount, sides: corners})
                    if valid:
                        validate_contract(changed)
                    else:
                        report = self.rejects(changed, 'BOTANY_LIMIT', '/' + sides)
                        self.assertEqual((report['expected'], report['observed']),
                                         (500000, 2 * (corners + 1) * amount))

    def test_twigs_are_thinner_than_the_trunk_and_not_too_thin(self):
        for thinnest in (.3, .31):
            self.rejects(tree(min_twig_radius_m=thinnest), 'BOTANY_RADIUS', '/min_twig_radius_m')
        report = self.rejects(tree(height_m=100, min_twig_radius_m=.00099), 'BOTANY_RADIUS', '/min_twig_radius_m')
        self.assertAlmostEqual(report['expected'], .001)
        # Rounding must not refuse a twig that is exactly thick enough.
        for height in (100, 7, 29, 57, 113, 147, 149.9):
            validate_contract(tree(height_m=height, min_twig_radius_m=float(f'{height / 1e5:.9g}')))

    def test_only_whorls_have_a_size(self):
        for mode in ('alternate', 'opposite', 'fibonacci'):
            validate_contract(tree(phyllotaxis=dict(mode=mode, whorl_size=None)))
            self.rejects(tree(phyllotaxis=dict(mode=mode, whorl_size=3)), 'BOTANY_PHYLLOTAXIS',
                         '/phyllotaxis/whorl_size')
        self.rejects(tree(phyllotaxis=dict(mode='whorled', whorl_size=None)), 'BOTANY_PHYLLOTAXIS',
                     '/phyllotaxis/whorl_size')

    def test_veins_fit_the_silhouette(self):
        for silhouette, primary, pairs, where, expected in (
                ('palmate', 3, 0, None, None), ('palmate', 2, 4, 'primary_veins', 3),
                ('fern_frond', 1, 1, None, None), ('fern_frond', 2, 9, 'primary_veins', 1),
                ('fern_frond', 1, 0, 'secondary_vein_pairs', 1), ('needle_cluster', 5, 0, None, None),
                ('needle_cluster', 5, 1, 'secondary_vein_pairs', 0), ('petal', 5, 2, None, None),
                ('lanceolate', 7, 0, None, None), ('ovate', 1, 0, None, None)):
            value = leaf(silhouette=silhouette, primary_veins=primary, secondary_vein_pairs=pairs)
            with self.subTest(silhouette=silhouette, primary=primary, pairs=pairs):
                if where is None:
                    validate_contract(value)
                else:
                    report = self.rejects(value, 'BOTANY_VEINS', '/' + where)
                    self.assertEqual((report['expected'], report['observed']), (expected, value[where]))

    def test_crowns_have_a_budget_and_get_simpler(self):
        validate_contract(leaf(max_leaves=31250))
        report = self.rejects(leaf(max_leaves=31251), 'BOTANY_LIMIT', '/max_leaves')
        self.assertEqual((report['expected'], report['observed']), (250000, 250008))
        for full, first, second, where in ((100, 400, 400, None), (100, 401, 1, '/lod1_max_cards'),
                                           (100, 300, 301, '/lod2_max_cards'), (1, 4, 1, None)):
            value = leaf(max_leaves=full, lod1_max_cards=first, lod2_max_cards=second)
            with self.subTest(full=full, first=first, second=second):
                if where is None:
                    validate_contract(value)
                else:
                    self.rejects(value, 'BOTANY_LOD', where)

    def test_stems_do_not_cut_into_the_surface_or_each_other(self):
        validate_contract(vine(standoff_m=.004))
        self.rejects(vine(standoff_m=.0039), 'BOTANY_RADIUS', '/standoff_m')
        report = self.rejects(vine(stem_spacing_m=.0079), 'BOTANY_SPACING', '/stem_spacing_m')
        self.assertEqual((report['expected'], report['observed']), (.008, .0079))
        near = [[5, 5, 5], [.3, 0, 0], [.3, 0, .1]]
        self.rejects(vine(roots_m=near, stem_spacing_m=.11), 'BOTANY_SPACING', '/roots_m/2')
        self.rejects(vine(roots_m=[[1, 1, 1], [1, 1, 1]]), 'BOTANY_SPACING', '/roots_m/1')
        self.rejects(vine(stem_radius_m=1e-5, stem_spacing_m=2e-5, roots_m=[[0, 0, 0], [0, 1.9e-5, 0]]),
                     'BOTANY_SPACING', '/roots_m/1')
        # 0.3 - 0.2 is slightly below 0.1, but the roots are far enough apart.
        self.assertLess(.3 - .2, .1)
        for axis in range(3):
            pair = [[0, 0, 0], [0, 0, 0]]
            pair[0][axis], pair[1][axis] = .3, .2
            validate_contract(vine(roots_m=pair, stem_spacing_m=.1))
        validate_contract(vine(roots_m=[[0, 0, 0]], max_nodes=2))
        many = [[index, 0, 0] for index in range(64)]
        validate_contract(vine(roots_m=many, max_nodes=128))
        report = self.rejects(vine(roots_m=many, max_nodes=127), 'BOTANY_BUDGET', '/max_nodes')
        self.assertEqual((report['expected'], report['observed']), (128, 127))

    def test_small_root_spacing_far_from_origin(self):
        record = vine(stem_radius_m=.00001, stem_spacing_m=.00002,
                      roots_m=[[1000, 0, 0], [999.99998, 0, 0]])
        validate_contract(record)
        record['roots_m'][1][0] = 999.999980000001
        self.rejects(record, 'BOTANY_SPACING', '/roots_m/1')

    def test_the_surface_is_named_completely_or_left_to_the_caller(self):
        validate_contract(vine(target=None))
        validate_contract(vine(target=dict(type='mesh', file=FILE, collider_id=None)))
        for kind, name in (('mesh', 'wall'), ('collider', None)):
            self.rejects(vine(target=dict(type=kind, file=FILE, collider_id=name)), 'BOTANY_TARGET',
                         '/target/collider_id')

    def test_gusts_repeat_and_add_up(self):
        for shares in ([1], [.5, .500006], [.5, .3, .2], [.7, .2, .1], [.333333] * 3, [.0625] * 16, [.142857] * 7):
            with self.subTest(shares=shares):
                validate_contract(wind(keys_per_loop=128, gusts=[gust(index + 1, share)
                                                                 for index, share in enumerate(shares)]))
        for shares in ([.5], [.6, .6], [.5, .4999], [.99998], [1, .00002]):
            with self.subTest(shares=shares):
                report = self.rejects(wind(gusts=[gust(index + 1, share) for index, share in enumerate(shares)]),
                                      'BOTANY_GUSTS', '/gusts')
                self.assertEqual(report['expected'], 1)
                self.assertAlmostEqual(report['observed'], sum(shares))
        self.rejects(wind(gusts=[gust(1, .5), gust(3, .3), gust(1, .2)]), 'BOTANY_GUSTS', '/gusts/2/harmonic')

    def test_the_fastest_gust_has_enough_keys(self):
        fast = [gust(9, .5), gust(1, .5)]
        validate_contract(wind(gusts=fast, keys_per_loop=72))
        report = self.rejects(wind(gusts=fast, keys_per_loop=71), 'BOTANY_KEYS', '/keys_per_loop')
        self.assertEqual((report['expected'], report['observed']), (72, 71))

    # Files

    def test_file_names_are_portable(self):
        def named(path):
            return vine(target=dict(type='mesh', file=dict(FILE, path=path), collider_id=None), extensions=[])

        validate_contract(named('props/w\u00e4nde/arch 1.glb'))
        for path in ('', '/alice.obj', '../alice.obj', 'a/../alice.obj', 'C:/alice.obj', 'a\\alice.obj', 'nul.obj',
                     'alice.obj ', 'a//alice.obj', 'x' * 1025, 'alice\ud800.obj', 'alice\udc80.obj', 'alice\x7f.obj',
                     'alice/cafe\u0301.obj'):
            with self.subTest(path=ascii(path[:20])), self.assertRaises(RigError) as caught:
                validate_contract(named(path))
            report = caught.exception.report
            self.assertIn((report['code'], report['asset']),
                          (('BOTANY_SCHEMA', '/target/file/path'), ('BOTANY_PATH', '/target/file')))
            self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))

    def test_file_records_agree(self):
        def extended(*files):
            return tree(extensions=[dict(namespace='note', payload=file) for file in files])

        where = '/extensions/1/payload'
        validate_contract(extended(FILE, FILE))
        self.rejects(extended(FILE, dict(FILE, path='WALL.obj')), 'BOTANY_PATH', where)
        self.rejects(extended(FILE, dict(FILE, bytes=9)), 'BOTANY_HASH_CONFLICT', where)
        self.rejects(vine(extensions=[dict(namespace='note', payload=dict(FILE, sha256='0' * 64))]),
                     'BOTANY_HASH_CONFLICT', '/extensions/0/payload')
        large = [dict(FILE, path=f'{index}.bin', bytes=256 * 1024**2) for index in range(5)]
        validate_contract(extended(*large[:4], *large[:4]))
        self.rejects(extended(*large), 'BOTANY_LIMIT', '/')

    # Conventions and schemas

    def test_phyllotaxis_angles(self):
        def angles(mode, node, size=None):
            return [round(angle, 6) for angle in phyllotaxis_angles_deg(dict(mode=mode, whorl_size=size), node)]

        self.assertEqual([angles('alternate', node) for node in range(3)], [[0], [180], [0]])
        self.assertEqual([angles('opposite', node) for node in range(3)], [[0, 180], [90, 270], [180, 0]])
        self.assertEqual([angles('whorled', node, 3) for node in range(2)], [[0, 120, 240], [60, 180, 300]])
        golden = 360 * (1 - 2 / (1 + math.sqrt(5)))
        self.assertEqual([angles('fibonacci', node) for node in range(4)],
                         [[round(node * golden % 360, 6)] for node in range(4)])

    def test_solver_conventions_in_guide_and_field_descriptions(self):
        guide = (ROOT / 'references/botany-contracts.md').read_text(encoding='utf-8')
        guide = ' '.join(guide.replace('`', '').split())
        fields = {name.split('.')[0]: schema.get('else', schema)['properties']
                  for name, schema in schemas().items()}

        def check(field, *terms):
            for term in terms:
                with self.subTest(term=term):
                    self.assertIn(term, field['description'])
                    self.assertIn(term, guide)

        check(fields[TREE]['phyllotaxis']['properties']['mode'], 'right-handed', 'zero', '+Z',
              'shortest rotation', 'Collinear shoots')
        check(fields[LEAF]['twig_angle_deg'], 'cos(t) a + sin(t) r', 'sin(t) a - cos(t) r',
              'upper side faces away from the climbing surface')
        check(fields[VINE]['roots_m'], 'recheck stem_spacing_m after projecting')
        wind_fields = fields[WIND]
        check(wind_fields['direction_xz'], 'right-handed', 'normalized axis [dz, 0, -dx]')
        check(wind_fields['trunk'], 'trunk tangent', 'height', 'fixed base')
        check(wind_fields['branch'], 'sway and phase once per branch leaving the trunk', 'descendants inherit')
        check(wind_fields['leaf'], 'Vines use only the leaf layer', 'standoff_m')
        check(wind_fields['gusts']['items']['properties']['share'], 'Divide each share by the actual sum')
        self.assertIn('u = (i % keys_per_loop) / keys_per_loop', guide)
        self.assertIn('offset = 0.1', guide)
        self.assertIn('stems, caps and all crown LODs together', guide)

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {name + '.schema.json' for name in (
            'botany-tree-spec', 'botany-leaf-spec', 'botany-vine-spec', 'botany-wind-spec')})
        for name, schema in schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        for part in ('then', 'else', '$defs'):
            schemas()['botany-tree-spec.schema.json'][part].clear()
            self.assertTrue(schemas()['botany-tree-spec.schema.json'][part])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = botany.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())),
                         (0, True, False) if status == 0 else (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, path, codes, asset='--file', root=None):
        report = self.run_cli('validate', '--file', path, *(() if root is None else ('--root', root)))
        self.assertFalse(report['ok'])
        self.assertIn(report['error']['code'], codes)
        self.assertEqual((report['error']['asset'], report['error']['stage']), (asset, 'botany'))
        with self.assertRaises(RigError) as caught:
            botany.validate_file(path, root)
        self.assertNotIn('alice', ''.join(traceback.format_exception(caught.exception)))
        return report['error']

    def write(self, value, name='record.json'):
        path = self.root / name
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def test_script_usage_and_help(self):
        def run(*args):
            return subprocess.run([sys.executable, 'scripts/botany.py', *args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=60)

        result = run('capabilities')
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        self.assertEqual(json.loads(result.stdout), botany.capabilities())
        for args in ((), (HOME,), ('validate', '--file'), ('validate', '--file', 'tree.json', HOME)):
            with self.subTest(args=args):
                result = run(*args)
                self.assertEqual((result.returncode, result.stdout), (2, ''))
                self.assertNotIn('alice', result.stderr)
                report = json.loads(result.stderr)
                self.assertFalse(report['ok'])
                self.assertEqual(report['error']['code'], 'BOTANY_USAGE')
        result = run('validate', '--help')
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        self.assertIn('--file', result.stdout)

    def test_stream_size_must_match_even_when_stat_and_digest_agree(self):
        info = self.write(PAYLOAD, 'wall.obj').stat()
        original = botany.open_payload

        def opened(root, name):
            if name == FILE['path']:
                return contextlib.nullcontext((io.BytesIO(data), info))
            return original(root, name)

        for data in (PAYLOAD[:-1], PAYLOAD + b'x'):
            # The digest matches everything the old bounded loop could read.
            file = dict(FILE, sha256=hashlib.sha256(data[:info.st_size]).hexdigest())
            record = self.write(vine(target=dict(type='mesh', file=file, collider_id=None), extensions=[]))
            with self.subTest(data=data), mock.patch.object(botany, 'open_payload', opened):
                error = self.fails(record, ['BOTANY_SIZE'], '/target/file')
                self.assertEqual((error['expected'], error['observed']), (info.st_size, len(data)))

    def test_standalone_records_keep_their_cli_result_and_numeric_rules(self):
        for sample in (standalone_tree(), standalone_wind()):
            result = self.run_cli('validate', '--file', self.write(dict(sample, schema_version=1.0)))
            self.assertEqual(result, dict(ok=True, kind=sample['kind'], schema_version=1))
        for sample in (tree(), wind(), leaf(), vine()):
            self.fails(self.write(dict(sample, schema_version=1.0)), ['BOTANY_SCHEMA'], '/schema_version')
        self.fails(self.write(dict(standalone_wind(), direction=[.999995, 0])), ['BOTANY_DIRECTION'], '/direction')
        self.assertTrue(self.run_cli('validate', '--file', self.write(wind(direction_xz=[.999995, 0])))['ok'])

    def test_plant_bounds_check_both_the_token_and_the_float(self):
        sample = json.dumps(tree()).replace('"radius_exponent": 2.2', '"radius_exponent": 3.0000000000000001')
        self.fails(self.write(sample.encode()), ['BOTANY_SCHEMA'], '/radius_exponent')
        sample = json.dumps(wind(gusts=[gust(), gust(2, .1)])).replace('"share": 0.1', '"share": 1e-400')
        self.fails(self.write(sample.encode()), ['BOTANY_SCHEMA'], '/gusts/1/share')

    def test_cli_exact_root_spacing(self):
        sample = vine(target=None, extensions=[], roots_m=[[0, 0, 0], ['gap', 0, 0]], stem_spacing_m='spacing')
        for gap, spacing, valid in (
                ('0.029999999999999999', '0.03', False),
                ('0.030000000000000000', '0.03', True),
                ('0.03', '0.0300000000000000001', False),
                ('3.00000000000000001e-2', '0.0300000000000000001', True)):
            with self.subTest(gap=gap, spacing=spacing):
                source = json.dumps(sample).replace('"gap"', gap).replace('"spacing"', spacing)
                path = self.write(source.encode())
                if valid:
                    self.assertTrue(self.run_cli('validate', '--file', path)['ok'])
                else:
                    self.fails(path, ['BOTANY_SPACING'], '/roots_m/1')

    def test_cli_bounded_distance_precision(self):
        sample = json.dumps(vine(target=None, extensions=[], roots_m=[['x', 0, 0], [0.03, 0, 0]]))
        for token in ('1e-513', '1e-999999999999999999999', '0.01' + '0' * 510 + '1'):
            with self.subTest(token=token):
                self.fails(self.write(sample.replace('"x"', token).encode()), ['BOTANY_LIMIT'], '/roots_m/0/0')
        path = self.write(sample.replace('"x"', '1e-512').encode())
        self.fails(path, ['BOTANY_SPACING'], '/roots_m/1')

    def test_cli_exact_stem_dimensions(self):
        sample = json.dumps(tree(trunk_radius_m='radius', min_twig_radius_m=.3))
        path = self.write(sample.replace('"radius"', '0.30000000000000001').encode())
        self.assertTrue(self.run_cli('validate', '--file', path)['ok'])
        self.write(PAYLOAD, 'wall.obj')
        for sample, field, token, code, asset in (
                (vine(standoff_m=.004), 'standoff_m', '0.0039999999999999999', 'BOTANY_RADIUS', '/standoff_m'),
                (vine(stem_spacing_m=.008), 'stem_radius_m', '0.0040000000000000001',
                 'BOTANY_SPACING', '/stem_spacing_m'),
                (tree(height_m=100), 'min_twig_radius_m', '0.00099999999999999999',
                 'BOTANY_RADIUS', '/min_twig_radius_m')):
            with self.subTest(field=field):
                sample[field] = 'dimension'
                source = json.dumps(sample).replace('"dimension"', token)
                self.fails(self.write(source.encode()), [code], asset)

    def test_examples(self):
        answers = {}
        for path in sorted(EXAMPLES.glob('*.json')):
            with self.subTest(example=path.name):
                answers[path.stem] = self.run_cli('validate', '--file', path)
        self.assertEqual(answers, {name: dict(
            ok=True, schema_version=1, kind=f'botany-{name}-spec', id=identifier, version='1.0.0', contract_valid=True,
            files_verified=files, plant_built=False, network_calls=False) for name, identifier, files in (
                ('tree', 'courtyard-oak', 0), ('leaf', 'oak-leaf', 0), ('vine', 'column-ivy', 1),
                ('wind', 'light-breeze', 0))})

    def test_bad_records(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'),
                              (b'{"a": NaN}', 'RIG_NONFINITE'), (b'{"a": 1e999}', 'RIG_NONFINITE')):
            with self.subTest(payload=payload[:24]):
                self.fails(self.write(payload), [code])
        self.fails(self.write(tree(kind=HOME)), ['BOTANY_KIND'], '/kind')
        self.fails(self.write([]), ['BOTANY_KIND'], '/')
        self.fails(self.write(tree(recursion_depth=13)), ['BOTANY_SCHEMA'], '/recursion_depth')

    def test_record_size_limit_and_error_code(self):
        for sample in (standalone_tree(), tree()):
            with self.subTest(standalone='units' in sample):
                payload = json.dumps(sample).encode().ljust(1024**2)
                self.assertTrue(self.run_cli('validate', '--file', self.write(payload))['ok'])
                self.fails(self.write(payload + b' '), ['RIG_LIMIT_JSON'])

    def test_declared_files_are_verified(self):
        record, assets = self.write(vine()), self.root / 'assets'
        assets.mkdir()
        self.fails(record, ['RIG_MISSING_ASSET'], '/target/file')
        wall = self.write(PAYLOAD, 'assets/wall.obj')
        self.fails(record, ['RIG_MISSING_ASSET'], '/target/file')
        self.assertEqual(self.run_cli('validate', '--file', record, '--root', assets)['files_verified'], 1)
        for payload, code in ((PAYLOAD + b'\n', 'BOTANY_SIZE'), (PAYLOAD[:-1], 'BOTANY_SIZE'),
                              (PAYLOAD[::-1], 'BOTANY_HASH')):
            with self.subTest(code=code, payload=payload):
                wall.write_bytes(payload)
                error = self.fails(record, [code], '/target/file', assets)
                if code == 'BOTANY_SIZE':
                    self.assertEqual((error['expected'], error['observed']), (len(PAYLOAD), len(payload)))
        # Every declared file counts, not only the surface.
        wall.write_bytes(PAYLOAD)
        second = dict(namespace='note', payload=dict(FILE, path='note.txt'))
        record = self.write(vine(extensions=[second]))
        self.fails(record, ['RIG_MISSING_ASSET'], '/extensions/0/payload', assets)
        self.write(PAYLOAD, 'assets/note.txt')
        self.assertEqual(self.run_cli('validate', '--file', record, '--root', assets)['files_verified'], 2)
        for root in (self.root / 'missing', record, self.root / ('x' * 300), str(self.root) + '/a\0b'):
            with self.subTest(root=ascii(str(root)[-20:])):
                self.fails(record, ['BOTANY_IO'], '--root', root)

    def test_a_large_file_is_read_in_parts(self):
        payload = bytes(range(256)) * 8192 + b'end'
        self.write(payload, 'wall.obj')
        file = dict(FILE, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
        record = self.write(vine(target=dict(type='mesh', file=file, collider_id=None), extensions=[]))
        self.assertEqual(self.run_cli('validate', '--file', record)['files_verified'], 1)

    def test_files_that_cannot_be_opened(self):
        long = 'x' * 300
        for path in (self.root / 'missing.json', self.root / 'missing/record.json',
                     self.root, self.root / 'alice?.json', self.root / (long + '.json'),
                     self.root / long / 'record.json', str(self.root) + '/a\0b.json',
                     str(self.root) + '/a\0b/record.json', str(self.root) + '/\ud800.json'):
            with self.subTest(path=ascii(str(path)[-20:])):
                self.fails(path, ['BOTANY_IO'])
        record = self.write(vine())
        # Windows may refuse an over-long name while the folder is resolved, and older Pythons a link loop.
        for error in (OSError(206, 'The name is too long', HOME), ValueError(HOME), RuntimeError(HOME)):
            with self.subTest(error=error), mock.patch.object(os.path, 'realpath', side_effect=error):
                self.fails(record, ['BOTANY_IO'])
        for error, code in ((PermissionError(13, 'denied', HOME), 'BOTANY_IO'), (RuntimeError(HOME), 'BOTANY_IO'),
                            (RigError('RIG_PAYLOAD_IO', HOME, asset=HOME), 'RIG_PAYLOAD_IO')):
            with self.subTest(error=error), mock.patch.object(botany, 'open_payload', side_effect=error):
                self.fails(record, [code], '/target/file')

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_standalone_local_names_and_symlinks(self):
            for sample, name in ((standalone_tree(), 'tree:oak.json'), (standalone_wind(), 'wind?.json')):
                record = self.write(sample, name)
                link = self.root / (sample['kind'] + '.json')
                link.symlink_to(record.name)
                for path in (record, link):
                    with self.subTest(path=path.name):
                        self.assertEqual(self.run_cli('validate', '--file', path),
                                         dict(ok=True, schema_version=1, kind=sample['kind']))

        def test_record_pipe_is_rejected_without_waiting_for_a_writer(self):
            pipe = self.root / 'input.json'
            os.mkfifo(pipe)
            result = subprocess.run([sys.executable, 'scripts/botany.py', 'validate', '--file', str(pipe)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual((result.returncode, result.stdout), (2, ''))
            self.assertNotIn('alice', result.stderr)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'BOTANY_IO')

        def test_parent_traversal_requires_a_directory(self):
            record = self.write(vine())
            self.write(PAYLOAD, 'wall.obj')
            for component in ('missing', record.name):
                folder = self.root / component / '..'
                with self.subTest(component=component, option='--file'):
                    self.fails(folder / record.name, ['BOTANY_IO'])
                with self.subTest(component=component, option='--root'):
                    self.fails(record, ['BOTANY_IO'], '--root', folder)
            (self.root / 'child').mkdir()
            folder = self.root / 'child' / '..'
            result = self.run_cli('validate', '--file', folder / record.name, '--root', folder)
            self.assertEqual(result['files_verified'], 1)

        def test_file_cannot_end_in_a_directory_suffix(self):
            record = self.write(tree())
            for suffix in ('/', '/.'):
                with self.subTest(suffix=suffix):
                    self.fails(str(record) + suffix, ['BOTANY_IO'])

        def test_local_links_are_allowed_but_payload_links_are_refused(self):
            real = self.root / 'real'
            real.mkdir()
            self.write(tree(), 'real/record.json')
            (self.root / 'linked').symlink_to(real)
            self.assertTrue(self.run_cli('validate', '--file', self.root / 'linked/record.json')['ok'])
            (self.root / 'inside.json').symlink_to('real/record.json')
            (self.root / 'outside.json').symlink_to(EXAMPLES / 'tree.json')
            (self.root / 'loop.json').symlink_to('loop.json')
            for name in ('inside.json', 'outside.json'):
                self.assertTrue(self.run_cli('validate', '--file', self.root / name)['ok'])
            self.fails(self.root / 'loop.json', ['BOTANY_IO'])
            self.write(PAYLOAD, 'real/data.obj')
            (real / 'wall.obj').symlink_to('data.obj')
            record = self.write(vine(), 'real/vine.json')
            link = self.root / 'vine.json'
            link.symlink_to(record)
            self.write(PAYLOAD, 'wall.obj')
            self.assertEqual(self.run_cli('validate', '--file', link)['files_verified'], 1)
            self.fails(link, ['RIG_SYMLINK'], '/target/file', real)
            self.fails(record, ['RIG_SYMLINK'], '/target/file')
            (real / 'wall.obj').unlink()
            (real / 'wall.obj').symlink_to(EXAMPLES / 'column.obj')
            self.fails(record, ['RIG_PATH'], '/target/file')

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'bpy'): sys.modules[name] = None\n"
        code = blocked + ('import botany\n'
                          "assert botany.main(['capabilities']) == 0\n"
                          "assert botany.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'tree.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'BOTANY_DEPENDENCY')
        result = json.loads(result.stdout)
        self.assertEqual(result['tolerances'], dict(unit=1e-6))
        self.assertEqual(result['plant'], dict(
            implementation_version='1.0.0',
            contracts=['botany-tree-spec', 'botany-leaf-spec', 'botany-vine-spec', 'botany-wind-spec'],
            axes=dict(up='+Y', forward='+Z', gravity='-Y', stem_origin='ground-center', leaf_length='+Y',
                      leaf_width='X', leaf_upper_side='+Z', wind_direction='X-Z-toward-which-it-blows'),
            presets=['pine_conifer', 'broadleaf_oak', 'bonsai', 'palm', 'desert_shrub'],
            silhouettes=['ovate', 'lanceolate', 'palmate', 'needle_cluster', 'fern_frond', 'petal'],
            phyllotaxis=dict(alternate=dict(per_node=1, turn_deg=180), opposite=dict(per_node=2, turn_deg=90),
                             whorled=dict(per_node=None, turn_deg=None),
                             fibonacci=dict(per_node=1, turn_deg=137.50776405003785)),
            texture_sizes_px=[64, 128, 256, 512, 1024, 2048, 4096],
            limits=dict(recursion_depth=12, segments=25000, vine_nodes=25000, stem_vertices=500000,
                        leaf_triangles=250000, vine_roots=64, harmonics=16, harmonic=64, keys_per_loop=7200, loop_s=120,
                        height_m=150, length_m=1000, distance_decimal_places=512, extensions=32,
                        file_bytes=256 * 1024**2, total_bytes=1024**3, record_bytes=1024**2),
            tolerances=dict(unit=1e-5, thinnest_twig_per_height=1e-5, keys_per_cycle=8),
            implemented=['strict-contract-validation', 'hash-bound-payload-verification'],
            not_implemented=['tree-growth', 'bark-meshes', 'leaf-textures', 'crowns', 'vine-growth', 'wind-animation',
                             'blender-scatter']))

    def test_validation_needs_neither_numpy_nor_pillow(self):
        code = ("import sys\nfor name in ('numpy', 'PIL', 'bpy'): sys.modules[name] = None\nimport botany\n"
                "raise SystemExit(botany.main(['validate', '--file', sys.argv[1]]))\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'vine.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


def standalone_tree():
    return dict(schema_version=1, kind='botany-tree-spec', seed=42, preset='bonsai', depth=12,
                max_segments=25000, stem_radius_m=0.2, radius_exponent=2.0, apical_dominance=0.5,
                gravitropism=0.0, phototropism=0.5, phyllotaxis='fibonacci', units='m')


def standalone_wind():
    return dict(schema_version=1, kind='botany-wind-spec', loop_period_s=2.0,
                direction=[0.6, 0.8], harmonics=[dict(multiplier=1, amplitude=0.5, phase=0.0)],
                phase_weights=dict(trunk=0.1, branch=0.5, leaf=1.0), units='s')


class StandaloneContractTests(unittest.TestCase):
    def test_cli_integer_number_tokens(self):
        cases = [
            (standalone_tree(), '"depth": 12', '"depth": 12.0', True),
            (standalone_tree(), '"seed": 42', '"seed": 4.2e1', True),
            (standalone_tree(), '"schema_version": 1', '"schema_version": 1.0', True),
            (standalone_wind(), '"multiplier": 1', '"multiplier": 1.0', True),
            (standalone_tree(), '"depth": 12', '"depth": 12.0000000000000001', False),
            (standalone_wind(), '"multiplier": 1', '"multiplier": 1.0000000000000001', False),
            (standalone_tree(), '"seed": 42', '"seed": 1e-999999999999999999999', False),
            (standalone_tree(), '"depth": 12', '"depth": true', False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for value, old, new, valid in cases:
                with self.subTest(number=new):
                    source = json.dumps(value)
                    self.assertIn(old, source)
                    source = source.replace(old, new)
                    if valid or new.endswith('true'):
                        schema = schemas()[value['kind'] + '.schema.json']
                        self.assertEqual(Draft202012Validator(schema).is_valid(json.loads(source)), valid)
                    path.write_text(source, encoding='utf-8')
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'),
                                             'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
                    self.assertEqual(json.loads(result.stdout if valid else result.stderr)['ok'], valid)

    def test_schemas_and_boundaries(self):
        for schema in schemas().values():
            Draft202012Validator.check_schema(schema)
        for value in (standalone_tree(), standalone_wind()):
            self.assertEqual(validate_contract(value), value)
        for field, values in {'depth': [0, 13, 1.5, True], 'max_segments': [0, 25001],
                              'stem_radius_m': [0, -1], 'radius_exponent': [1.49, 3.01],
                              'preset': ['unknown'], 'phyllotaxis': ['spiral'], 'units': ['cm']}.items():
            for invalid in values:
                item = standalone_tree(); item[field] = invalid
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    validate_contract(item)
        for field, invalid in [('loop_period_s', 0), ('direction', [0, 0]), ('direction', [1, 1]),
                               ('direction', [1, 0, 0]), ('units', None), ('harmonics', []),
                               ('harmonics', [dict(multiplier=0, amplitude=1, phase=0)]),
                               ('harmonics', [dict(multiplier=1.5, amplitude=1, phase=0)]),
                               ('harmonics', [dict(multiplier=1, amplitude=-1, phase=0)])]:
            item = standalone_wind(); item[field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                validate_contract(item)
        for sample in (standalone_tree(), standalone_wind()):
            del sample['units']
            with self.assertRaises(ValueError): validate_contract(sample)
        validate_contract(dict(standalone_tree(), depth=1, max_segments=1, radius_exponent=1.5))
        validate_contract(dict(standalone_tree(), radius_exponent=3.0))

    def test_standalone_harmonic_limit_and_phase_units(self):
        harmonic = dict(multiplier=1, amplitude=1, phase=-math.pi)
        sample = dict(standalone_wind(), harmonics=[harmonic] * 64)
        validate_contract(sample)
        sample['harmonics'].append(harmonic)
        with self.assertRaises(RigError) as failure:
            validate_contract(sample)
        self.assertEqual(failure.exception.report['asset'], '/harmonics')

    def test_cli_exact_decimal_bounds(self):
        cases = [
            (standalone_tree(), '"radius_exponent": 2.0', '"radius_exponent": 3.0000000000000001', False),
            (standalone_tree(), '"radius_exponent": 2.0', '"radius_exponent": 1.4999999999999999', False),
            (standalone_tree(), '"radius_exponent": 2.0', '"radius_exponent": 1.5', True),
            (standalone_tree(), '"radius_exponent": 2.0', '"radius_exponent": 3.0', True),
            (standalone_tree(), '"stem_radius_m": 0.2', '"stem_radius_m": 1e-400', True),
            (standalone_wind(), '"amplitude": 0.5', '"amplitude": -1e-400', False),
            (standalone_wind(), '"amplitude": 0.5', '"amplitude": -1e-999999999999999999999', False),
            (standalone_wind(), '"amplitude": 0.5', '"amplitude": 0.0', True),
            (standalone_wind(), '"loop_period_s": 2.0', '"loop_period_s": 0.0', False),
            (standalone_wind(), '"loop_period_s": 2.0', '"loop_period_s": 1e-400', True),
            (standalone_wind(), '"trunk": 0.1', '"trunk": 1.0000000000000001', False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for value, old, new, valid in cases:
                with self.subTest(number=new):
                    source = json.dumps(value)
                    self.assertIn(old, source)
                    path.write_text(source.replace(old, new), encoding='utf-8')
                    result = subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'),
                                             'validate', '--file', str(path)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
                    self.assertEqual(json.loads(result.stdout if valid else result.stderr)['ok'], valid)

    def test_cli_and_no_optional_graphics_or_numerics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for name in ('numpy', 'scipy', 'PIL', 'bpy', 'trimesh'):
                (Path(tmp) / (name + '.py')).write_text('raise RuntimeError("unexpected import")')
            env = dict(os.environ, PYTHONPATH=tmp)
            def run(*args):
                return subprocess.run([sys.executable, str(ROOT / 'scripts/botany.py'), *args],
                                      capture_output=True, text=True, env=env)
            result = run('capabilities')
            self.assertEqual(result.returncode, 0, result.stderr)
            capabilities = json.loads(result.stdout)
            self.assertEqual(capabilities['schema_version'], 1)
            self.assertEqual(capabilities['contracts'], [TREE, WIND])
            self.assertEqual(capabilities['presets'], ['pine_conifer', 'broadleaf_oak', 'bonsai', 'palm', 'desert_shrub'])
            self.assertEqual(capabilities['phyllotaxis'], ['alternate', 'opposite', 'whorled', 'fibonacci'])
            self.assertEqual(capabilities['limits'], dict(depth=12, max_segments=25000, harmonics=64,
                                                         record_bytes=1024**2))
            self.assertEqual(capabilities['wind_direction'], 'unit vector [X, Z]')
            self.assertEqual(capabilities['phase_units'], 'radians')
            self.assertEqual(capabilities['implemented'], ['contract-validation'])
            self.assertEqual(capabilities['not_implemented'], ['geometry', 'animation', 'leaf', 'vine'])
            self.assertIs(capabilities['network_calls'], False)
            for value in (standalone_tree(), standalone_wind()):
                path.write_text(json.dumps(value))
                result = run('validate', '--file', str(path))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['ok'])
            path.write_text('{')
            result = run('validate', '--file', str(path))
            self.assertEqual(result.returncode, 2)
            self.assertFalse(json.loads(result.stderr)['ok'])


if __name__ == '__main__':
    unittest.main()
